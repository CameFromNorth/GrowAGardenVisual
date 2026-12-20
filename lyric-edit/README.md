# Lyric edit (kinetik tipografi) — dikey 1080x1920

Referans alınan tarz: iki renkli zemin her kelimede yer değiştirir, kelimeler farklı
boyutlarda sıkı bir küme halinde üst üste dizilir, kümenin bulanık bir "yankısı"
arkada durur, kamera yavaşça kayar; vinyet + film greni.

Sözler ve müzik demoya özgüdür (kendi yazdığımız sözler, `music.py` ile üretilen altyapı).

## Kullanım

    python3 music.py out/music.wav 18           # demo altyapı (istersen kendi sesini kullan)
    python3 render.py demo.json out/video.mp4 --audio out/music.wav
    python3 render.py demo.json out/onizleme.mp4 --preview   # hızlı 15 fps önizleme

## demo.json

- `colors`: iki ton (zemin/yazı her kelimede takas olur)
- `phrases[].lines[]`: satırlar; her kelime `{"w": metin, "t": saniye, "s": boyut çarpanı}`
- `blank_frames`: yazının tek kare kaybolduğu anlar (vuruş efekti)
- `end_fade`: sondaki kararma süresi

Kendi sesine uyarlamak için sadece `t` değerlerini vuruşlara göre değiştir.

## İngilizce versiyon (referans sesin vuruşlarına göre)

    python3 render.py demo-en.json out/lyric-edit-en.mp4

`demo-en.json` içindeki kelime zamanları, referans videodaki kelime girişlerinden
(zemin renginin değiştiği kareler) ölçüldü. Sözler orijinaldir. Video sessiz çıkar:
sesi TikTok'ta "Bu sesi kullan" ile ya da CapCut'ta 0:00'dan başlatarak ekle.
