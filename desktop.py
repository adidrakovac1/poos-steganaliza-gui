"""Desktop verzija: pokreće interfejs u pozadini i prikazuje ga u vlastitom prozoru.
Pokretanje: python desktop.py"""
import atexit
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

# U instaliranoj Mac aplikaciji (PyInstaller) fajlovi su u folderu sys._MEIPASS/program.
ZAPAKOVANO = getattr(sys, "frozen", False)
KORIJEN = Path(sys._MEIPASS) / "program" if ZAPAKOVANO else Path(__file__).resolve().parent
LOG = Path.home() / ".poos_gui.log"
CEKANJE = """<body style="font-family:-apple-system,'Segoe UI',sans-serif;display:flex;height:95vh;align-items:center;
justify-content:center;color:#191919"><div style="text-align:center"><h2>Detekcija skrivenih poruka u slikama</h2>
<p style="color:#666">%s</p></div></body>"""


def slobodan_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pokreni_server(port):
    """Proces sa interfejsom. Gasi se čim se glavni proces završi (tada se zatvara stdin), i kada je nasilno ugašen."""
    def prati():
        if os.name == "nt":
            # Na Windowsu se ne smije blokirajuće čitati stdin: dok nit čeka na pipe, učitavanje DLL-a sa C runtimeom
            # (npr. numpy/OpenBLAS) zove GetFileType na stdin i zaglavi pod loader lockom, pa stane cijeli server.
            # Zato se čeka da se ugasi glavni proces, preko njegovog handlea.
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x00100000, False, int(os.environ.get("POOS_RODITELJ", "0")))  # SYNCHRONIZE
            if not h:
                return
            k32.WaitForSingleObject(h, 0xFFFFFFFF)
        else:
            # os.read umjesto sys.stdin: nit koja drži bravu sys.stdin ruši Python pri gašenju
            while os.read(0, 1024):
                pass
        os._exit(0)

    threading.Thread(target=prati, daemon=True).start()
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(KORIJEN / "app.py"), "--server.headless=true", f"--server.port={port}",
                "--server.address=127.0.0.1", "--server.fileWatcherType=none",
                "--global.developmentMode=false"]
    try:
        cli.main()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)          # bez čekanja na preostale niti


def main():
    import webview

    port = slobodan_port()
    log = open(LOG, "w", encoding="utf-8")
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    komanda = [sys.executable] if ZAPAKOVANO else [sys.executable, str(KORIJEN / "desktop.py")]
    server = subprocess.Popen([*komanda, "--server", str(port)], cwd=KORIJEN, stdin=subprocess.PIPE,
                              stdout=log, stderr=log, env={**os.environ, "POOS_RODITELJ": str(os.getpid())}, **kw)

    def ugasi():
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(5)
            except subprocess.TimeoutExpired:
                server.kill()

    atexit.register(ugasi)
    webview.settings["ALLOW_DOWNLOADS"] = True
    prozor = webview.create_window("Detekcija skrivenih poruka u slikama", html=CEKANJE % "Pokrećem aplikaciju...",
                                   width=1360, height=900, min_size=(900, 650))

    def cekaj():
        for _ in range(720):   # do 3 minute, za prvo pokretanje na sporijem računaru
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as r:
                    if r.status == 200:
                        prozor.load_url(f"http://127.0.0.1:{port}")
                        return
            except OSError:
                pass
            time.sleep(0.25)
        prozor.load_html(CEKANJE % f"Pokretanje nije uspjelo. Detalji su u fajlu {LOG}")

    threading.Thread(target=cekaj, daemon=True).start()
    webview.start()          # vraća se kada korisnik zatvori prozor
    ugasi()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) == 3 and sys.argv[1] == "--server":
        pokreni_server(int(sys.argv[2]))
    else:
        main()
