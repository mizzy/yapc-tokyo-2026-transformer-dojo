use strict;
use warnings;
use Dojo;

binmode STDIN,  ':encoding(UTF-8)';
binmode STDOUT, ':encoding(UTF-8)';
my $model = Dojo->new();
my $text  = do { local $/; <STDIN> // '' };

# START: Generate one text piece at a time with next.

my $story = '';
for ( 1 .. 60 ) {
    my $piece = $model->next( $text . $story );
    last if $piece eq '';
    $story .= $piece;
}
print $story, "\n";

# END: replacement region.
