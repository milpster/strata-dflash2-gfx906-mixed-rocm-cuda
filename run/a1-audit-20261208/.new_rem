        # the old "UNATTRIBUTED-REMAINS" label was WRONG. profile_report()
        # accumulates its printed total over EVERY printed component
        # (verify.cpp:2747-2749), so verify is covered by the two stage totals
        # plus the printed stage line, and what the wait/xfer subtraction leaves
        # is the per-layer GPU COMPUTE block - fully attributed, not missing.
        # The only anomaly test is the reconciliation delta D between the
        # profile's window domain and the decode-timing window domain.
        rem = (f["verify"] or 0.0) - (w0 + x0 + w1 + x1 + (f["stage"] or 0.0))
        ver = f["verify"] or 0.0
        D = (ver - ((t0 or 0.0) + (t1 or 0.0)) - (f["stage"] or 0.0)
             if (t0 is not None and t1 is not None) else None)
        Dpct = (100.0 * abs(D) / ver) if (D is not None and ver > 0) else None
        # era-comparable remainder (the Dec-5/hunt formula: verify minus the
        # printed reach + host + stage). Kept ONLY for the era comparison; it is
        # not the profile's remainder.
        rem_era = ver - ((f["reach"] or 0.0) + (f["host"] or 0.0) + (f["stage"] or 0.0))
        print()
        print("    ACCOUNTING (A2):")
        print("      stage0 wait %.2f + xfer %.2f | stage1 wait %.2f + xfer %.2f | printed stage %.2f | verify %.2f" % (
            w0, x0, w1, x1, f["stage"] or 0.0, ver))
        print("      per-layer GPU compute = verify - (s0 wait+xfer + s1 wait+xfer + printed stage) = %.2f ms/win" % rem)
        if D is None:
            verdict = "NO-VERDICT (stage total missing)"
            print("      REMAINDER VERDICT: %s | remainder = per-layer GPU compute %.2f ms/win | reconciliation ? ms/win (?)" % (
                verdict, rem))
        else:
            verdict = "PROFILE-COVERS-VERIFY"
            if Dpct is not None and Dpct > 3.0:
                verdict = "VERDICT-RECONCILIATION-HIGH"
