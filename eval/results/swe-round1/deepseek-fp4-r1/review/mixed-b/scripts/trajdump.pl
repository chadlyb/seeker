#!/usr/bin/perl
# trajdump.pl <traj.json>: print each step as text: assistant reasoning, commands, truncated tool output.
use strict; use warnings; use JSON::PP;
binmode STDOUT, ':utf8';
local $/; open my $F, '<', $ARGV[0] or die; my $d = decode_json(<$F>); close $F;
my $max = $ARGV[1] // 1500; my $i = 0;
sub txt { my $c = shift; return '' unless defined $c; return $c unless ref $c;
  return join("\n", map { ref $_ ? ($_->{text} // '') : $_ } @$c) if ref $c eq 'ARRAY'; return encode_json($c); }
for my $m (@{$d->{messages}}) {
  my $r = $m->{role} // '?'; my $t = txt($m->{content});
  $i++;
  next if $i <= 2 && $r =~ /system/;
  $t = substr($t, 0, $max) . " ...[cut " . (length($t) - $max) . "]" if $r !~ /assistant/ && length($t) > $max;
  print "\n##### $i $r\n$t\n";
  my $rc = $m->{reasoning_content} // ($m->{provider_specific_fields} ? $m->{provider_specific_fields}{reasoning_content} : undef);
  print "[reasoning] $rc\n" if defined $rc && !ref $rc;
  for my $tc (@{$m->{tool_calls} // []}) { print "[call] ", ($tc->{function}{arguments} // ''), "\n"; }
}
my $ms = $d->{info}{model_stats} // {};
print "\n##### info exit=", ($d->{info}{exit_status} // '?'), " stats=", encode_json($ms), "\n";
