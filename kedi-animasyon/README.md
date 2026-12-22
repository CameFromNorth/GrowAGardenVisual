# Pottenger'ın Kedileri: kil stop-motion animasyonu

Blender (`bpy`, Cycles) ile kare kare çekilmiş 43 saniyelik dikey (1080x1920) film. Kare hızı gerçek stop-motion gibi 12 kare/sn.

| Dosya | İş |
|---|---|
| `sdf.py` | kil yoğurma: mesafe alanlarından mesh, her poz için hafif "el değmiş" varyasyon |
| `doku.py` | parmak izli kil, boyalı karton, ahşap dokuları (`out/tex`) |
| `mats.py` | malzemeler |
| `kukla.py`, `esya.py` | kediler, insanlar, biftekler, tencere, tabelalar |
| `sahneler.py` | 8 sahnenin pozları |
| `zaman.py` | seslendirmeden sahne süreleri ve altyazı zamanları |
| `muzik.py` | müzik (FluidSynth) ve efektler |
| `kurgu.py` | büyütme, film dokusu, altyazı, ses miksi |

```sh
pip install bpy scikit-image scipy numpy pillow mido soundfile
for t in kil fon_yesil fon_pas fon_mavi fon_krem masa raf; do python3 doku.py $t; done
./cek.sh "s1 s2 s3 s4 s5 s6 s7 s8"   # kareler (GPU'suz ~2 saat)
python3 muzik.py && python3 kurgu.py  # -> out/film.mp4
```

`font/` içindeki yazı tipleri Google Fonts'tan, SIL Open Font License.
