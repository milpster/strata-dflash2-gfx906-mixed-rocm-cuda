
    {
      t = strftime("%Y-%m-%dT%H:%M:%S%z", systime(), 0)
      l = $0
      if (l ~ /strata serve: prompt/) {
        if (match(l, /strata serve: prompt ([0-9]+) tokens = ([0-9]+) reused [+] ([0-9]+)( of ([0-9]+))? read in ([0-9]+) ms [(]([0-9.]+) tok.s[)], ([0-9]+) generated in ([0-9]+) ms [(]([0-9.]+) tok.s[)]/, m)) {
          tail = substr(l, RSTART + RLENGTH + 1)
          sub(/^[, ]+/, "", tail)
          printf "%s [judge] prompt=%s reused=%s read_ms=%s pp_tps=%s gen=%s gen_ms=%s tg_tps=%s tail=%s\n", t, m[1], m[2], m[6], m[7], m[8], m[9], m[10], tail
        } else {
          printf "%s [judge] UNPARSED %s\n", t, l
        }
        fflush(); next
      }
      if (l ~ /slow read context/) { printf "%s [eng] %s\n", t, l; fflush(); next }
      if (l ~ /below 512 MiB/ || l ~ /MiB of VRAM free/) { printf "%s [eng] VRAM-ADVISORY %s\n", t, l; fflush(); next }
      if (l ~ /conversation cache: parked to disk/ || l ~ /conversation cache: disk park streamed/) { printf "%s [eng] CACHE-PARK %s\n", t, l; fflush(); next }
      if (l ~ /no-retry page fault/ || l ~ /GPU reset begin/) { printf "%s [fault] KERNEL %s\n", t, l; fflush(); next }
    }
