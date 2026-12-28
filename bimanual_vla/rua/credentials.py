"""Keep verified Remote RUA tokens in the desktop credential store."""
import os
import shlex
import subprocess

from . import client


def _root1_token():
    # Fixed SSH destination and RUA instance. Never read the other Dashboard's credentials.
    command = r"sed -n 's/^export BIMANUAL_VLA_SERVER_TOKEN=//p' ~/.config/bimanual-vla-rua/server.env"
    # The GUI launcher prepends Conda libraries, which can break system OpenSSH's libcrypto.
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    try:
        result = subprocess.run(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=4", "root1-usb", command],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=8, check=True, text=True, env=env,
        )
        token, = shlex.split(result.stdout)
        if not token:
            raise ValueError
        return token
    except (OSError, subprocess.SubprocessError, ValueError):
        raise RuntimeError("Cannot get RUA token via root1-usb. Check SSH or enter credentials.") from None


def _account(url, user):
    return "bimanual-vla/rua/" + client.dashboard_url(url), "user:" + user.strip() if user.strip() else "api-token"


def connect(url, user, secret, session_token):
    service, account = _account(url, user)
    note = "Token saved"
    if not secret:
        auto = client.dashboard_url(url) == client.DEFAULT_URL and user.strip() == "root1"
        token = session_token
        if not token:
            try:
                import keyring
                token = keyring.get_password(service, account)
            except Exception:
                if not auto:
                    raise RuntimeError("Keyring unavailable. Enter a password or API token.") from None
        if token:
            try:
                token, status = client.connect(url, "", token)
                return token, status, "Token reused"
            except client.Unauthorized:
                if not auto:
                    raise
        if not auto:
            raise ValueError("No saved token. Enter a password or API token.")
        token, status = client.connect(client.DEFAULT_URL, "", _root1_token())
        note = "SSH token saved"
    else:
        token, status = client.connect(url, user, secret)
    try:
        import keyring
        keyring.set_password(service, account, token)
    except Exception:
        return token, status, "Keyring unavailable · session only"
    return token, status, note


def forget(url, user):
    service, account = _account(url, user)
    try:
        import keyring
        if keyring.get_password(service, account) is not None:
            keyring.delete_password(service, account)
    except Exception:
        raise RuntimeError("Could not clear the saved token. Check your keyring.") from None
    return "Token cleared."
