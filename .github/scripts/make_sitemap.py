#!/usr/bin/env python3
"""Genera sitemap.xml per una documentazione pdoc pubblicata su GitHub Pages.

Uso:
  python3 make_sitemap.py <cartella_output_pdoc> <url_base>

Esempio:
  python3 make_sitemap.py docs https://giuseppe-macario.github.io/TrainingDistribuito

Elenca tutte le pagine .html generate da pdoc: l'indice (la presentazione del
progetto) e una pagina per ogni modulo. Un modulo nuovo entra nella sitemap da solo.
Il file viene scritto in <cartella_output_pdoc>/sitemap.xml.
"""
import os
import sys
from xml.sax.saxutils import escape


def pdoc_paths(out_dir):
    paths = []
    for root, _, files in os.walk(out_dir):
        for name in files:
            if not name.endswith(".html") or name == "404.html":
                continue
            rel = os.path.relpath(os.path.join(root, name), out_dir).replace(os.sep, "/")
            if rel == "index.html":
                rel = ""
            elif rel.endswith("/index.html"):
                rel = rel[: -len("index.html")]
            paths.append("/" + rel)
    # l'indice per primo, poi i moduli in ordine alfabetico
    return sorted(set(paths), key=lambda p: (p != "/", p))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out_dir, base = sys.argv[1], sys.argv[2].rstrip("/")
    paths = pdoc_paths(out_dir)
    if not paths:
        sys.exit("Nessuna pagina .html trovata: controlla la cartella di output di pdoc.")
    urls = "\n".join(f"  <url><loc>{escape(base + p)}</loc></url>" for p in paths)
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
           f"{urls}\n</urlset>\n")
    with open(os.path.join(out_dir, "sitemap.xml"), "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"sitemap.xml: {len(paths)} URL")


if __name__ == "__main__":
    main()
