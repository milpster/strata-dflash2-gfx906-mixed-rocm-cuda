#!/usr/bin/env python3
"""Regenerate tests/fixture.nsys.sqlite from the documented nsys export tables."""
import os
import sqlite3

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixture.nsys.sqlite")


def main() -> None:
    if os.path.exists(PATH):
        os.remove(PATH)
    con = sqlite3.connect(PATH)
    con.execute("CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT)")
    con.executemany("INSERT INTO StringIds(id,value) VALUES(?,?)", [
        (1, "q8_1_expert_gemm"), (2, "q8k_expert_gemm"), (3, "cudaMemcpyAsync"),
        (4, "cudaLaunchKernel"), (5, "cudaStreamSynchronize")])
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,"
                "deviceId INTEGER,streamId INTEGER,nameId INTEGER,correlationId INTEGER)")
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?)", [
        (1_000_000, 1_500_000, 0, 7, 1, 100),
        (1_500_000, 2_100_000, 0, 7, 1, 101),
        (2_100_000, 2_400_000, 0, 8, 2, 102),
        (2_400_000, 2_450_000, 0, 7, 2, 103)])
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,"
                "nameId INTEGER,correlationId INTEGER)")
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?)", [
        (900_000, 905_000, 4, 100), (1_490_000, 1_495_000, 3, 101),
        (2_090_000, 2_095_000, 4, 102), (2_390_000, 2_400_000, 5, 103)])
    con.execute("CREATE TABLE META_DATA_EXPORT(name TEXT, value TEXT)")
    con.execute("INSERT INTO META_DATA_EXPORT VALUES('EXPORT_SCHEMA_VERSION','3.24.0')")
    con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME"
                "(utcEpochNs INTEGER, utcTime TEXT, localTime TEXT)")
    con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES(?,?,?)",
                (1_700_000_000_000_000_000, "2026-12-10T19:19:13", "2026-12-10T20:19:13"))
    con.commit()
    con.close()
    pair = os.path.join(os.path.dirname(PATH), "clock-pair.txt")
    with open(pair, "w", encoding="utf-8") as fh:
        fh.write("""# test fixture: decode-start -> nsys start pair
# one python3 -S call per stamp: MONOTONIC, MONOTONIC_RAW, wall, RAW, MONOTONIC
marker=decode-start
wall_before_s=1699999998.000000000
wall_after_s=1699999998.005000000
mono_before_s=1000.000000000
mono_before_end_s=1000.000050000
raw_before_s=999.000000000
raw_before_end_s=999.000050000
mono_after_s=1000.005000000
mono_after_end_s=1000.005050000
raw_after_s=999.005000000
raw_after_end_s=999.005050000
mono_residual_before_ms=0.050
mono_residual_after_ms=0.050
btime_s=1699998998
start_rc=0
shutdown_rc=0
engine_pid=unknown
""")
    zero = os.path.join(os.path.dirname(PATH), "fixture.zero-kernel.sqlite")
    if os.path.exists(zero):
        os.remove(zero)
    con = sqlite3.connect(zero)
    con.execute("CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO StringIds(id,value) VALUES(1,'q8_1_expert_gemm')")
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,"
                "deviceId INTEGER,streamId INTEGER,nameId INTEGER,correlationId INTEGER)")
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,"
                "nameId INTEGER,correlationId INTEGER)")
    con.execute("CREATE TABLE META_DATA_EXPORT(name TEXT, value TEXT)")
    con.execute("INSERT INTO META_DATA_EXPORT VALUES('EXPORT_SCHEMA_VERSION','3.24.0')")
    con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME"
                "(utcEpochNs INTEGER, utcTime TEXT, localTime TEXT)")
    con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES(?,?,?)",
                (1_700_000_000_000_000_000, "2026-12-10T19:19:13", "2026-12-10T20:19:13"))
    con.commit()
    con.close()
    print(PATH)
    print(pair)
    print(zero)


if __name__ == "__main__":
    main()