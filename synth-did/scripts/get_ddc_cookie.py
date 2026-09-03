#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path


# 环境配置
ENVIRONMENTS = {
    "guonei": {
        "host": "bigdata.xiaojukeji.com",
        "name": "国内",
    },
    "meidong": {
        "host": "bigdata.intra.didiglobal.com",
        "name": "美东",
    },
    "国内": {
        "host": "bigdata.xiaojukeji.com",
        "name": "国内",
    },
    "美东": {
        "host": "bigdata.intra.didiglobal.com",
        "name": "美东",
    },
}


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)


def get_safe_storage_secret():
    services = [
        "Chrome Safe Storage",
        "Google Chrome Safe Storage",
        "Microsoft Edge Safe Storage",
        "Arc Safe Storage",
    ]
    for svc in services:
        p = run(["security", "find-generic-password", "-w", "-s", svc])
        if p.returncode == 0:
            value = p.stdout.decode("utf-8", errors="replace").strip()
            if value:
                return value
    raise RuntimeError("Unable to read browser safe storage key from macOS keychain.")


def derive_key(secret):
    return hashlib.pbkdf2_hmac("sha1", secret.encode("utf-8"), b"saltysalt", 1003, 16)


def looks_printable(text):
    if not text:
        return False
    if "\ufffd" in text:
        return False
    good = sum(1 for ch in text if ch.isprintable() or ch in "\t\r\n")
    return good / len(text) > 0.9


def decrypt_value(enc, key_hex):
    if not enc:
        return ""

    blob = enc
    if blob.startswith(b"v10") or blob.startswith(b"v11"):
        blob = blob[3:]

    p = subprocess.run(
        [
            "openssl",
            "enc",
            "-d",
            "-aes-128-cbc",
            "-K",
            key_hex,
            "-iv",
            (" " * 16).encode("utf-8").hex(),
        ],
        input=blob,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if p.returncode != 0:
        return ""

    raw = p.stdout
    # Newer Chrome stores a 32-byte prefix before plaintext.
    if len(raw) > 32:
        tail = raw[32:].decode("utf-8", errors="replace")
        if looks_printable(tail):
            return tail

    full = raw.decode("utf-8", errors="replace")
    if looks_printable(full):
        return full

    return full


def iter_browser_cookie_dbs():
    home = Path.home()
    browser_roots = [
        home / "Library/Application Support/Google/Chrome",
        home / "Library/Application Support/Microsoft Edge",
        home / "Library/Application Support/Arc/User Data",
    ]
    seen = set()
    for root in browser_roots:
        if not root.exists():
            continue
        # Chromium profiles are usually named Default / Profile N, but guest or
        # custom profiles can also contain valid cookies.
        for profile_dir in sorted(root.iterdir()):
            if not profile_dir.is_dir():
                continue
            cookie_db = profile_dir / "Cookies"
            if cookie_db.exists() and cookie_db not in seen:
                seen.add(cookie_db)
                yield cookie_db


def get_candidate_cookie_dbs():
    dbs = list(iter_browser_cookie_dbs())
    if dbs:
        return dbs

    home = Path.home()
    return [
        home / "Library/Application Support/Google/Chrome/Default/Cookies",
        home / "Library/Application Support/Google/Chrome/Profile 1/Cookies",
        home / "Library/Application Support/Microsoft Edge/Default/Cookies",
        home / "Library/Application Support/Arc/User Data/Default/Cookies",
    ]


def load_cookies(db_path, host, path):
    with tempfile.TemporaryDirectory(prefix="ddc_cookie_") as tmp:
        copy_path = Path(tmp) / "Cookies.db"
        shutil.copy2(db_path, copy_path)
        conn = sqlite3.connect(copy_path)
        try:
            cur = conn.cursor()
            rows = cur.execute(
                """
                select name, value, encrypted_value
                from cookies
                where host_key = ?
                  and path = ?
                order by name
                """,
                (host, path),
            ).fetchall()
            if not rows:
                rows = cur.execute(
                    """
                    select name, value, encrypted_value
                    from cookies
                    where host_key = ?
                    order by path desc, name
                    """,
                    (host,),
                ).fetchall()
            return rows
        finally:
            conn.close()


def build_cookie(rows, key_hex):
    cookies = {}
    for name, value, encrypted_value in rows:
        if value:
            cookies[name] = value
            continue
        dec = decrypt_value(encrypted_value, key_hex)
        if dec:
            cookies[name] = dec

    if "ddc_ticket" not in cookies:
        return ""
    # Keep compact but compatible set.
    preferred = [
        "_OMGID",
        "current_odin_platform",
        "didi_locale",
        "fp",
        "__hash__wa",
        "__hash__cache",
        "user-fingerprint-water-mark",
        "ENG_prod_SESSION_ID",
        "username",
        "ddc_ticket",
    ]
    ordered = []
    for name in preferred:
        if name in cookies:
            ordered.append(f"{name}={cookies[name]}")
    for name in sorted(cookies.keys()):
        if name not in preferred:
            ordered.append(f"{name}={cookies[name]}")
    return "; ".join(ordered)


def infer_mail_user(cookie):
    value = ""
    for part in str(cookie or "").split(";"):
        item = part.strip()
        if item.startswith("username="):
            value = item.split("=", 1)[1]
            break
    if not value:
        return ""
    if "@" in value:
        return value
    return value + "@didiglobal.com"


def main():
    parser = argparse.ArgumentParser(description="Extract bigdata cookie from local browser cookie DB.")
    parser.add_argument("--env", default="guonei", choices=["guonei", "meidong", "国内", "美东"],
                        help="环境选择: guonei/国内 (国内), meidong/美东 (美东)")
    parser.add_argument("--host", default="", help="Explicit host (overrides --env)")
    parser.add_argument("--path", default="/")
    parser.add_argument("--db", default="", help="Explicit Cookies DB path")
    parser.add_argument("--json", action="store_true", help="Print cookie metadata as JSON")
    args = parser.parse_args()

    # 根据环境选择 host
    if args.host:
        host = args.host
    else:
        env_config = ENVIRONMENTS.get(args.env)
        if not env_config:
            print(f"Unknown environment: {args.env}. Use 'guonei' or 'meidong'.", file=sys.stderr)
            return 1
        host = env_config["host"]

    secret = get_safe_storage_secret()
    key_hex = derive_key(secret).hex()

    dbs = [Path(args.db)] if args.db else get_candidate_cookie_dbs()
    attempted = []
    for db in dbs:
        if not db.exists():
            continue
        attempted.append(str(db))
        rows = load_cookies(str(db), host, args.path)
        cookie = build_cookie(rows, key_hex)
        if cookie:
            if args.json:
                print(
                    json.dumps(
                        {
                            "cookie": cookie,
                            "mail_user": infer_mail_user(cookie),
                            "source_db": str(db),
                            "host": host,
                            "env": args.env,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                print(cookie)
            return 0

    attempted_desc = ", ".join(attempted) if attempted else "(no cookie DB found)"
    print(
        f"No valid ddc_ticket cookie found for host={host} path={args.path}. "
        f"Checked DBs: {attempted_desc}",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
