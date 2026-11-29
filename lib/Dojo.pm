package Dojo;

# Perl binding of the Transformer dojo native kit (ABI major 3).
# The operations come from abi/operations.json of the kit: one generic
# marshaller turns each schema entry into a method.

use strict;
use warnings;
use Carp qw(croak);
use Encode ();
use File::Spec;
use FFI::Platypus 2.00;
use FFI::Platypus::Buffer qw(scalar_to_buffer buffer_to_scalar);
use JSON::PP ();

package Dojo::Error {
    use overload '""' => sub { "$_[0]{category}: $_[0]{message}" }, fallback => 1;
    sub new      { my ( $class, %a ) = @_; bless {%a}, $class }
    sub throw    { my $class = shift; die $class->new(@_) }
    sub category { $_[0]{category} }
    sub message  { $_[0]{message} }
}

package Dojo::R::Bytes  { use FFI::Platypus::Record; record_layout_1(qw(opaque data size_t len)) }
package Dojo::R::Status { use FFI::Platypus::Record; record_layout_1(qw(uint32 code uint64 error)) }
package Dojo::R::Ctx    { use FFI::Platypus::Record; record_layout_1(qw(uint64 model uint64 group)) }
package Dojo::R::Config {
    use FFI::Platypus::Record;
    record_layout_1( map { ( uint32 => $_ ) }
          qw(dim hidden_dim n_layers n_heads n_kv_heads vocab_size seq_len shared_classifier) );
}
package Dojo::R::TensorInput {
    use FFI::Platypus::Record;
    record_layout_1(qw(opaque data size_t byte_len uint32 dtype uint32 rank uint64[4] shape));
}
package Dojo::R::View {
    use FFI::Platypus::Record;
    record_layout_1(qw(opaque data size_t byte_len uint32 dtype uint32 rank uint64[4] shape uint64 lease));
}
package Dojo::R::Policy { use FFI::Platypus::Record; record_layout_1(qw(float t uint32 k float lr float clip)) }
package Dojo::R::TuneOptions {
    use FFI::Platypus::Record;
    # DojoPolicy is nested; its fields are 4-byte aligned, so flattening keeps the C layout.
    record_layout_1(qw(uint32 steps uint32 count uint32 tokens float t uint32 k float lr float clip));
}
package Dojo::R::UpdateResult {
    use FFI::Platypus::Record;
    record_layout_1(qw(float reward float loss uint32 revision uint64 pieces uint64 lengths));
}

my @CODES = qw(OK INVALID_ARGUMENT INVALID_HANDLE WRONG_KIND FOREIGN_CONTEXT CLOSED
  BUSY PANIC EXHAUSTED FORKED INTERNAL);
my ( $F32, $U32, $U8 ) = ( 1, 2, 3 );

my %RECORD = (
    DojoBytes        => 'Dojo::R::Bytes',
    DojoStatus       => 'Dojo::R::Status',
    DojoCallContext  => 'Dojo::R::Ctx',
    DojoConfig       => 'Dojo::R::Config',
    DojoTensorInput  => 'Dojo::R::TensorInput',
    DojoTensorViewInfo => 'Dojo::R::View',
    DojoPolicy       => 'Dojo::R::Policy',
    DojoTuneOptions  => 'Dojo::R::TuneOptions',
    DojoUpdateResult => 'Dojo::R::UpdateResult',
);
my %SCALAR = ( u64 => 'uint64', u32 => 'uint32', f32 => 'float', usize => 'size_t' );

our $KIT = $ENV{DOJO_KIT}
  or croak 'Set DOJO_KIT to the root of the extracted dojo-native kit';
my $SCHEMA = JSON::PP->new->decode( slurp("$KIT/abi/operations.json") );
my $MANIFEST = JSON::PP->new->decode( slurp("$KIT/manifest.json") );

my $FFI = FFI::Platypus->new( api => 2, lib => "$KIT/$MANIFEST->{library}" );
my ( %FN, %FARGS );
for my $f ( @{ $SCHEMA->{functions} } ) {
    my @types = map { ffi_type( $_->{type} ) } @{ $f->{args} };
    my $ret = ffi_type( $f->{returns} );
    next if grep { !defined } $ret, @types;    # state import/export: not used by the workshop
    $FN{ $f->{name} }    = $FFI->function( $f->{name} => \@types => $ret );
    $FARGS{ $f->{name} } = $f->{args};
}

my $abi = $FN{dojo_abi_major}->call;
croak "ABI mismatch: library $abi, manifest $MANIFEST->{abi_major}, binding 3"
  unless $abi == 3 && $MANIFEST->{abi_major} == 3;

sub ffi_type {
    my ($t) = @_;
    return $SCALAR{$t} if $SCALAR{$t};
    return "record($RECORD{$t})" if $RECORD{$t};
    return 'opaque' if $t eq '*const DojoBytes';
    if ( $t =~ /^\*mut (\w+)$/ ) {
        return "$SCALAR{$1}*" if $SCALAR{$1};
        return "record($RECORD{$1})*" if $RECORD{$1};
    }
    return undef;
}

sub slurp {
    open my $fh, '<:raw', $_[0] or croak "$_[0]: $!";
    local $/;
    return scalar <$fh>;
}

# ---- native plumbing ------------------------------------------------------

sub check {
    my ($st) = @_;
    return if $st->code == 0;
    my $message = '';
    if ( $st->error ) {
        my $b = Dojo::R::Bytes->new;
        if ( $FN{dojo_error_message}->call( $st->error, $b )->code == 0 ) {
            $message = Encode::decode( 'UTF-8', buffer_to_scalar( $b->data, $b->len ) );
        }
        $FN{dojo_error_release}->call( $st->error );
    }
    Dojo::Error->throw( category => $CODES[ $st->code ] // "CODE_" . $st->code, message => $message );
}

sub native { my $name = shift; check( $FN{$name}->call(@_) ) }

sub span {    # $keep holds the byte string alive until the call returns
    my ( $keep, $bytes ) = @_;
    push @$keep, \$bytes;
    my ( $p, $n ) = scalar_to_buffer( ${ $keep->[-1] } );
    return Dojo::R::Bytes->new( data => $n ? $p : undef, len => $n );
}

sub utf8_bytes { Encode::encode( 'UTF-8', "$_[0]" ) }

sub import_tensor {
    my ( $self, $owned, $dtype, $shape, $packed ) = @_;
    my ( $p, $n ) = scalar_to_buffer($packed);
    my @shape = ( @$shape, (0) x ( 4 - @$shape ) );
    my $out = 0;
    native( dojo_tensor_import => $self->{model},
        Dojo::R::TensorInput->new(
            data => $n ? $p : undef, byte_len => $n, dtype => $dtype,
            rank => scalar @$shape, shape => \@shape ),
        \$out );
    push @$owned, $out;
    return $out;
}

sub read_tensor {    # consumes the tensor handle
    my ($t) = @_;
    my $v = Dojo::R::View->new;
    my $ok = eval { native( dojo_tensor_view => $t, $v ); 1 };
    my $err = $@;
    unless ($ok) { $FN{dojo_tensor_release}->call($t); die $err }
    my $bytes = $v->byte_len ? buffer_to_scalar( $v->data, $v->byte_len ) : '';
    $FN{dojo_view_release}->call( $v->lease );
    $FN{dojo_tensor_release}->call($t);
    my @shape = @{ $v->shape }[ 0 .. $v->rank - 1 ];
    my @values = unpack( { $F32 => 'f*', $U32 => 'L*', $U8 => 'C*' }->{ $v->dtype }, $bytes );
    return { bytes => $bytes, shape => \@shape, values => \@values };
}

sub to_rows {
    my ($t) = @_;
    my $v = $t->{values};
    return [@$v] if @{ $t->{shape} } < 2;
    my $w = $t->{shape}[1];
    return [ map { [ @$v[ $_ * $w .. $_ * $w + $w - 1 ] ] } 0 .. $t->{shape}[0] - 1 ];
}

sub to_pieces {
    my ( $pieces, $lengths ) = @_;
    my ( $off, @out ) = (0);
    for my $len ( @{ $lengths->{values} } ) {
        push @out, substr( $pieces->{bytes}, $off, $len );
        $off += $len;
    }
    return \@out;
}

# UTF-8 decoding as the WHATWG Encoding Standard does it: one U+FFFD for
# each maximal invalid subpart, and the byte order mark stays.
sub decode_text {
    my @b = unpack 'C*', $_[0];
    my ( $out, $i ) = ( '', 0 );
    while ( $i < @b ) {
        my $c = $b[$i];
        my ( $need, $lo, $hi, $cp );
        if    ( $c < 0x80 )               { $out .= chr $c; $i++; next }
        elsif ( $c >= 0xC2 && $c <= 0xDF ) { ( $need, $cp ) = ( 1, $c & 0x1F ) }
        elsif ( $c >= 0xE0 && $c <= 0xEF ) { ( $need, $cp ) = ( 2, $c & 0x0F ) }
        elsif ( $c >= 0xF0 && $c <= 0xF4 ) { ( $need, $cp ) = ( 3, $c & 0x07 ) }
        else                               { $out .= "\x{FFFD}"; $i++; next }
        ( $lo, $hi ) = $c == 0xE0 ? ( 0xA0, 0xBF ) : $c == 0xED ? ( 0x80, 0x9F )
          : $c == 0xF0 ? ( 0x90, 0xBF ) : $c == 0xF4 ? ( 0x80, 0x8F ) : ( 0x80, 0xBF );
        my $j = $i + 1;
        while ( $need && $j < @b && $b[$j] >= $lo && $b[$j] <= $hi ) {
            $cp = ( $cp << 6 ) | ( $b[$j] & 0x3F );
            ( $lo, $hi ) = ( 0x80, 0xBF );
            $need--;
            $j++;
        }
        $out .= $need ? "\x{FFFD}" : chr $cp;
        $i = $j;
    }
    return $out;
}

# ---- models -----------------------------------------------------------------

sub session_lang { my $l = $ENV{DOJO_SESSION_LANG}; defined $l && length $l ? $l : 'en' }

sub new {
    my ( $class, %o ) = @_;
    return $class->load( $o{path} // File::Spec->catfile( $KIT, 'model', session_lang(), 'model.q4' ) );
}

sub load {
    my ( $class, $path ) = @_;
    my @keep;
    my $m = 0;
    native( dojo_model_load => span( \@keep, utf8_bytes( absolute($path) ) ), span( \@keep, '' ), \$m );
    return bless { model => $m, group => 0 }, $class;
}

sub pretraining {
    my ( $class, %o ) = @_;
    my $dir = $o{dir} // File::Spec->catdir( $KIT, 'model', 'pretrain_' . session_lang() );
    my @keep;
    my $m = 0;
    native( dojo_model_pretraining => span( \@keep, utf8_bytes( absolute($dir) ) ), \$m );
    return bless { model => $m, group => 0 }, $class;
}

# Model paths resolve against the kit root, not the working directory.
sub absolute { File::Spec->file_name_is_absolute( $_[0] ) ? $_[0] : File::Spec->catfile( $KIT, $_[0] ) }

sub save {
    my ( $self, $path, %o ) = @_;
    my @keep;
    native( dojo_model_save => $self->{model}, span( \@keep, utf8_bytes($path) ), $o{training} ? 1 : 0 );
}

sub close {
    my ($self) = @_;
    return unless $self->{model};
    my $m = delete $self->{model};
    $FN{dojo_model_close}->call($m);
}

sub DESTROY { $_[0]->close }

sub ctx { Dojo::R::Ctx->new( model => $_[0]{model}, group => $_[0]{group} ) }

sub config {
    my ($self) = @_;
    my $c = Dojo::R::Config->new;
    native( dojo_model_config => $self->ctx, $c );
    my %c = map { $_ => $c->$_ } qw(dim hidden_dim n_layers n_heads n_kv_heads vocab_size seq_len);
    return {
        %c,
        shared_classifier => $c->shared_classifier ? JSON::PP::true : JSON::PP::false,
        head_size => $c{dim} / $c{n_heads},
        rope_theta => 10000.0, bos => 1, eos => 2, model => '',
    };
}

sub tokenizer {
    my ($self) = @_;
    my ( $merges, $bytes ) = ( 0, 0 );
    native( dojo_tokenizer => $self->ctx, \$merges, \$bytes );
    my $m = to_rows( read_tensor($merges) );
    my $b = read_tensor($bytes)->{values};
    $m = [] unless ref $m->[0];
    return {
        left   => [ map { $_->[0] } @$m ],
        right  => [ map { $_->[1] } @$m ],
        merged => [ map { $_->[2] } @$m ],
        bytes  => $b,
        bos    => 1,
    };
}

# ---- schema-driven operations -----------------------------------------------

# Helpers have a native function but no schema entry; they use the same marshaller.
my %HELPER = (
    softmax         => [ [ [ x => 'rows', row => 1 ] ], [ [ y => 'rows', 'out' ] ] ],
    generate_text   => [ [ [ text => 'str' ], [ steps => 'u32' ] ], [ [ text => 'str', 'out' ] ] ],
    generate_tokens => [ [ [ text => 'str' ], [ steps => 'u32' ] ], [ [ text => 'str', 'out' ] ] ],
    random          => [ [], [ [ value => 'f32', 'out' ] ] ],
    held_out        => [ [], [ [ value => 'f32', 'out' ] ] ],
    pretrain => [ [ [ updates => 'u32' ], [ lr => 'f32' ], [ every => 'u32' ] ], [ [ text => 'str', 'out' ] ] ],
);

our %OP = map { $_->{name} => $_ } @{ $SCHEMA->{operations} };
for my $name ( keys %HELPER ) {
    my ( $args, $results ) = @{ $HELPER{$name} };
    $OP{$name} = {
        name      => $name,
        native    => { function => $SCHEMA->{helpers}{$name} },
        arguments => [ map { { name => $_->[0], kind => $_->[1], native => [ $_->[0] ], row => $_->[3] } } @$args ],
        results   => [ map { { name => $_->[0], kind => $_->[1], native => [ $_->[2] ] } } @$results ],
    };
}

# The SDK's next samples with t and k (defaults 0.8 and 40), which only
# dojo_sample_next_text takes; dojo_next_text is the greedy pick.
$OP{next} = {
    %{ $OP{next} },
    native    => { function => 'dojo_sample_next_text' },
    arguments => [
        @{ $OP{next}{arguments} },
        { name => 't', kind => 'f32', optional => 1, native => ['t'] },
        { name => 'k', kind => 'u32', optional => 1, native => ['k'] },
    ],
};

# Defaults of the browser SDK; the C ABI takes every argument explicitly.
my %DEFAULT = (
    tune => sub {
        my ( $s, $a ) = @_;
        $a->{count} //= 8; $a->{tokens} //= 64; $a->{t} //= 0.8; $a->{k} //= 40;
        $a->{lr} //= 0.0003; $a->{clip} //= 1; $a->{language} //= session_lang();
    },
    verifier  => sub { $_[1]{language} //= session_lang() },
    rlvr_step => sub { $_[1]{t} //= 0.8; $_[1]{k} //= 40 },
    next      => sub { $_[1]{t} //= 0.8; $_[1]{k} //= 40 },
    loss      => sub {
        my ( $s, $a ) = @_;
        $a->{t} //= 1;
        my $x = $a->{x};
        $a->{k} //= !@$x ? 0 : ref $x->[0] ? scalar @{ $x->[0] } : scalar @$x;
    },
    grad   => sub { $_[1]{t} //= 1; $_[1]{k} //= $_[0]->config->{vocab_size} },
    sample => sub { $_[1]{t} //= 1; $_[1]{k} //= $_[0]->config->{vocab_size} },
);

# Calls that end the training group of this model after success.
my %ENDS_GROUP = map { $_ => 1 } qw(optimize grad_abort rlvr_step);

our $AUTOLOAD;

sub AUTOLOAD {
    my $self = shift;
    ( my $name = $AUTOLOAD ) =~ s/.*:://;
    return if $name eq 'DESTROY';
    my $op = $OP{$name} or croak "Dojo has no operation $name";
    return $self->call_op( $op, @_ );
}

sub can { my ( $self, $name ) = @_; $self->SUPER::can($name) || ( $OP{$name} && sub { shift->call_op( $OP{$name}, @_ ) } ) }

sub call_op {
    my ( $self, $op, @args ) = @_;
    my @required = grep { !$_->{optional} } @{ $op->{arguments} };
    my %a;
    $a{ $_->{name} } = shift @args for @required;
    croak "$op->{name}: odd number of named arguments" if @args % 2;
    %a = ( %a, @args );
    $DEFAULT{ $op->{name} }->( $self, \%a ) if $DEFAULT{ $op->{name} };

    my ( @keep, @owned, %native, $row );
    my $result = eval {
        for my $arg ( @{ $op->{arguments} } ) {
            my $v = $a{ $arg->{name} };
            next unless defined $v;
            my @n = @{ $arg->{native} };
            my $k = $arg->{kind};
            my @vals;
            if ( $k eq 'str' ) { @vals = span( \@keep, utf8_bytes($v) ) }
            elsif ( $k eq 'str[]' ) {
                my $packed = join '', map { pack 'QQ', $_->data // 0, $_->len } map { span( \@keep, utf8_bytes($_) ) } @$v;
                push @keep, \$packed;
                @vals = ( @$v ? ( scalar_to_buffer( ${ $keep[-1] } ) )[0] : undef, scalar @$v );
            }
            elsif ( $k eq 'u32' || $k eq 'f32' ) { @vals = ($v) }
            elsif ( $k eq 'u32[]' ) { @vals = $self->import_tensor( \@owned, $U32, [ scalar @$v ], pack 'L*', @$v ) }
            elsif ( $k eq 'f32[]' ) {
                $v = [$v] if $arg->{scalar} && !ref $v;
                if ( native_scalar( $op, $n[0] ) ) {
                    Dojo::Error->throw( category => 'ValueError', message => "$arg->{name} must be one number" )
                      unless @$v == 1;
                    @vals = ( $v->[0] );
                }
                else { @vals = $self->import_tensor( \@owned, $F32, [ scalar @$v ], pack 'f*', @$v ) }
            }
            elsif ( $k eq 'u32[][]' ) {
                @vals = (
                    $self->import_tensor( \@owned, $U32, [ scalar map {@$_} @$v ], pack 'L*', map {@$_} @$v ),
                    $self->import_tensor( \@owned, $U32, [ scalar @$v ], pack 'L*', map { scalar @$_ } @$v ),
                );
            }
            elsif ( $k eq 'rows' ) {
                if ( $arg->{row} && ( !@$v || !ref $v->[0] ) ) { $v = [$v]; $row = 1 }
                my $w = @$v ? scalar @{ $v->[0] } : 0;
                Dojo::Error->throw( category => 'ValueError', message => "$arg->{name} rows differ in width" )
                  if grep { @$_ != $w } @$v;
                @vals = $self->import_tensor( \@owned, $F32, [ scalar @$v, $w ], pack 'f*', map {@$_} @$v );
            }
            else { croak "unsupported argument kind $k" }
            set_path( \%native, $n[$_], $vals[$_] ) for 0 .. $#n;
        }

        my $fname = $op->{native}{function};
        my ( @call, %out );
        for my $p ( @{ $FARGS{$fname} } ) {
            my ( $pn, $pt ) = @{$p}{qw(name type)};
            if    ( $pn eq 'context' ) { push @call, $self->ctx }
            elsif ( exists $native{$pn} ) {
                my $v = $native{$pn};
                push @call, ref $v eq 'HASH' ? $RECORD{$pt}->new( flatten($v) ) : $v;
            }
            elsif ( $pt =~ /^\*mut (\w+)$/ ) {
                if ( $RECORD{$1} ) { $out{$pn} = $RECORD{$1}->new; push @call, $out{$pn} }
                else               { my $z = 0; $out{$pn} = \$z; push @call, $out{$pn} }
            }
            else { croak "$fname: no value for $pn" }
        }
        native( $fname => @call );

        $self->{group} = ${ $out{out_group} } if exists $out{out_group};
        $self->{group} = 0 if $ENDS_GROUP{ $op->{name} };

        my %r;
        for my $res ( @{ $op->{results} } ) {
            my @n = map { out_value( \%out, $_ ) } @{ $res->{native} };
            my $k = $res->{kind};
            next if $res->{derived};
            $r{ $res->{name} } =
                $k eq 'f32' || $k eq 'u32' ? $n[0]
              : $k eq 'u32[]'   ? read_tensor( $n[0] )->{values}
              : $k eq 'bytes[]' ? ( @n > 1 ? to_pieces( map { read_tensor($_) } @n ) : [ read_tensor( $n[0] )->{bytes} ] )
              : $k eq 'str'     ? decode_text( read_tensor( $n[0] )->{bytes} )
              : $k eq 'rows'    ? to_rows( read_tensor( $n[0] ) )
              :                   croak "unsupported result kind $k";
            $r{ $res->{name} } = $r{ $res->{name} }[0] if $k eq 'rows' && $row;
        }
        for my $res ( grep { ( $_->{derived} // '' ) eq 'pieces' } @{ $op->{results} } ) {
            $r{ $res->{name} } = decode_text( join '', @{ $r{pieces} } );
        }
        my @names = map { $_->{name} } @{ $op->{results} };
        @names == 0 ? undef : @names == 1 ? $r{ $names[0] } : \%r;
    };
    my $err = $@;
    $FN{dojo_tensor_release}->call($_) for @owned;
    die $err if $err;
    return $result;
}

sub native_scalar {    # is this native parameter a plain f32 rather than a tensor?
    my ( $op, $pn ) = @_;
    my ($p) = grep { $_->{name} eq $pn } @{ $FARGS{ $op->{native}{function} } };
    return $p && $p->{type} eq 'f32';
}

sub set_path {
    my ( $h, $path, $v ) = @_;
    my @p = split /\./, $path;
    my $last = pop @p;
    $h = $h->{$_} //= {} for @p;
    $h->{$last} = $v;
}

sub flatten {
    my ($h) = @_;
    return map { ref $h->{$_} eq 'HASH' ? flatten( $h->{$_} ) : ( $_ => $h->{$_} ) } keys %$h;
}

sub out_value {
    my ( $out, $path ) = @_;
    my ( $name, $field ) = split /\./, $path;
    my $o = $out->{$name};
    return $field ? $o->$field : ref $o eq 'SCALAR' ? $$o : $o;
}

1;
