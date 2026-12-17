import collections
p="/mnt/srcds/ai/iq3xxs-ud/native_experts.txt"
try:
    lines=[l for l in open(p) if l.strip() and not l.startswith("#")]
except FileNotFoundError:
    print("no file"); raise SystemExit
print(len(lines),"rows"); print(lines[0][:200])
