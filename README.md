# CSE303 – Derin Öğrenme Modellerinde Zaman / Bellek / Enerji / Performans Analizi

Konu 2 (Deep Learning), veri seti CIFAR-10, donanım MacBook Pro M3 (GPU = MPS).

## Modeller (deneyde kullanılan sırayla)
| Model | Parametre | MACs / görüntü |
|---|---|---|
| MLP | 1.707.274 | 1,7 M |
| SmallCNN | 25.626 | 1,6 M |
| MediumCNN | 814.570 | 39,2 M |
| ResNet18 | 11.173.962 | 555,4 M |

## Çalıştırma

Terminalde proje klasörüne geçin:
```bash
cd ~/Desktop/cse303_dl_project
```

**1) Hızlı deneme (~2–3 dk).** Her şeyin çalıştığını kontrol eder, sonuçlar `results_quick/` klasörüne yazılır.
```bash
.venv/bin/python run_experiments.py --quick
```

**2) Asıl deney (~3–3,5 saat).** Önce şifrenizi girin; bu, gerçek enerji ölçümü (powermetrics) için gerekli:
```bash
sudo -v
```
Hemen ardından:
```bash
caffeinate -i .venv/bin/python run_experiments.py
```
- `caffeinate -i` deney sürerken Mac'in uykuya geçmesini engeller.
- Şarj aleti takılı olsun, diğer programlar kapalı olsun, başlangıçtaki 10 sn boyunca bilgisayara dokunmayın (boşta güç ölçülür).
- Ekranda `idle power = ... W` yazısını görürseniz gerçek ölçüm çalışıyor demektir. `powermetrics not available` yazarsa `sudo -v` yapmadan başlattınız: Ctrl+C ile durdurup tekrar başlatın.
- Yarıda kesilirse aynı komutla tekrar başlatın, kaldığı yerden devam eder.

**3) Sadece grafikleri yeniden çizmek için:**
```bash
.venv/bin/python run_experiments.py --plot-only
```

## Deney protokolü (raporun Methodology bölümü için)
- Veri boyutları: eğitim setinin %25 / %50 / %100'ü (12.500 / 25.000 / 50.000 görüntü), sınıf dengeli ve iç içe alt kümeler
- Test: 10.000 görüntünün tamamı
- 5 tekrar (seed 42–46), sonuçlar ortalama ± std
- Adam, lr = 1e-3, batch 128 (eğitim ve tahmin için aynı), 10 epoch, veri artırma yok (tüm modeller için aynı)
- Tekrarlar en dış döngüde: ısınma ve termal etkiler tüm modellere eşit dağılır
- Ölçümden önce her model bir kez ısıtılır, GPU çekirdek derlemesi ölçüme girmez
- **Süre:** `time.perf_counter` + `torch.mps.synchronize()`
- **Tahmin süresi ve enerjisi:** Test seti üzerinde tam geçişler en az 3 sn boyunca tekrarlanır, toplam değer geçiş sayısına (`infer_passes`) bölünür. Tek geçiş küçük modellerde ~10 ms sürer, güç ölçümünün 200 ms aralığından çok kısa olduğu için doğrudan ölçülemez.
- **GPU belleği (`peak_gpu_mem_*`):** Modele ait tepe tensör belleği. Eğitimde ağırlık + gradyan + Adam durumları + aktivasyonlar, tahminde ağırlık + aktivasyonlar. Veri seti tensörleri hariç tutulur.
  - Eğitimde forward, backward ve optimizer adımlarından sonra, tahminde her katmandan sonra `torch.mps.current_allocated_memory()` ile örneklenir.
  - Eğitim bittikten sonra gradyanlar, eğitim verisi ve önbellek boşaltılır, tahmin belleği bu temiz durumdan ölçülür.
  - `gpu_driver_mem_*` sütunları Metal sürücüsünün ayırdığı toplam alanı (önbellek dahil) bilgi amaçlı verir.
- **Enerji:** macOS `powermetrics` ile CPU+GPU+ANE gücü 200 ms'de bir ölçülür, E = Σ P·Δt. `*_net_j` sütunları boşta gücü çıkarılmış enerjidir. sudo yoksa CodeCarbon tahminine düşer, hangisinin kullanıldığı `energy_method` sütununda yazar.
- **Tahmin ölçeklenmesi:** En büyük eğitim setiyle eğitilen model, test setinin %25 / %50 / %100'ü (2.500 / 5.000 / 10.000 görüntü) üzerinde ayrıca ölçülür. Teori: T_inf = O(n_test · MACs).
- **CO₂:** enerji × 0,44 kg CO₂/kWh. Bu Türkiye için yaklaşık bir değer; raporda kaynağını gösterin veya `--carbon-intensity` ile değiştirin.

## Raporda belirtilmesi gerekenler (Methodology / Limitations)
- **Enerji ölçümü:** Gerçek güç ölçümü yalnızca Mac'te, `sudo -v` ile `powermetrics` kullanılarak yapılır. Başka bilgisayarda ya da sudo olmadan CodeCarbon devreye girer ve sonuç kısmen tahmine dayanır. `powermetrics` de duvar prizinden ölçmez: çipin kendi sayaçlarından CPU+GPU+ANE gücünü verir ve yalnızca bu programın değil, **tüm sistemin** tüketimini kapsar. Bu yüzden boşta güç çıkarılmış `net` enerji de raporlanır.
- **RAM:** `peak_ram_*` tüm Python sürecinin belleğidir (Python, PyTorch, veri seti), yalnızca modelin değil. `ram_delta_*` ölçüm sırasındaki artışı gösterir. Apple Silicon'da RAM ve GPU belleği ortaktır (unified memory); modelin gerçek bellek maliyeti `peak_gpu_mem_*` sütunlarındadır.
- **Tahmin ve eğitim verisi boyutu:** Test seti sabit (10.000) olduğu için, eğitim verisi büyüdükçe tahmin süresinin değişmesi beklenmez. Tahmin maliyeti O(n_test · MACs) olup n_train'den bağımsızdır. Düz çizgi teoriyle uyumludur. Tahmin tarafındaki ölçeklenme `inference_scaling.png` grafiğinde test boyutuna göre gösterilir.
- **Bellek ve veri boyutu:** GPU belleği veri boyutundan bağımsızdır; teorik olarak O(parametre + batch · aktivasyon) olarak beklenir.

## Çıktılar (`results/`)
| Dosya | İçerik |
|---|---|
| `raw_results.csv` | Her tekil çalıştırmanın tüm ölçümleri |
| `summary.csv` | Model × veri boyutu için mean ve std |
| `table_mean_std.md / .csv` | Makaleye konacak "mean ± std" tablosu |
| `model_info.csv` | Parametre sayısı, model boyutu (MB), MACs |
| `inference_scaling.csv` / `_summary.csv` | Test boyutuna göre tahmin süresi, enerjisi ve belleği |
| `inference_scaling_exponents.csv` | T_inf ∝ n_testᵏ için ölçülen k (teori: k ≈ 1) |
| `figures/inference_scaling.png` | Test boyutuna göre tahmin süresi, enerjisi ve belleği |
| `scaling_exponents.csv` | süre ∝ nᵏ için ölçülen k (teori: k ≈ 1) |
| `system_info.json` | Donanım, işletim sistemi, kütüphane sürümleri, boşta güç |
| `figures/scaling_*.png` | Veri boyutuna göre ölçeklenme eğrileri |
| `figures/tradeoff_*.png` | Doğruluk – maliyet trade-off grafikleri |
| `figures/theory_vs_measured_time.png` | Teorik iş (3·E·n·MACs) – ölçülen süre |
| `figures/bars_full_data.png` | Tam veride enerji ve bellek karşılaştırması |
