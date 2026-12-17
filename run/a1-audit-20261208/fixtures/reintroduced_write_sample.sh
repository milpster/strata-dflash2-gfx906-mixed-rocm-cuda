# plausible re-introductions of an INVALID write, for pattern-strength checking only
touch "$REC.INVALID"
printf x > "$rec.INVALID"
echo "$1" > "2.INVALID"
write_invalid "$1"
