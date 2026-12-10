"""B'nin PR'ından sonra README ve NOT.md'deki bozuk karakterleri düzeltir.
Kullanım (proje ana klasöründen): python fix_after_merge.py
"""
import re

p = "README.md"
s = open(p, encoding="utf-8").read()
s = s.replace("M1 sonu?lar?", "M1 sonuçları")
# B'nin tablosundaki Durum sütunu: '?' -> ✅ (Windows'ta emoji kaybolmuş)
lines = s.split("\n")
for i, l in enumerate(lines):
    if l.startswith("| ") and ("| ? |" in l or "| ? (" in l):
        l = l.replace("| ? |", "| ✅ |").replace("| ? (", "| ✅ (")
        lines[i] = l
s = "\n".join(lines)
open(p, "w", encoding="utf-8").write(s)

p = "results/_tani/NOT.md"
s = open(p, encoding="utf-8").read()
s = s.replace("$\theta", "$\\theta")          # '\t' sekme karakterine dönüşmüş
open(p, "w", encoding="utf-8").write(s)

left = [l for l in open("README.md", encoding="utf-8") if "?" in l and "| ?" in l]
print("README düzeltildi; kalan '| ?' satırı:", len(left))
print("NOT.md θ düzeltildi:", "\\theta" in open("results/_tani/NOT.md", encoding="utf-8").read())
