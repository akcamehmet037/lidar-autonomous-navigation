\# Sensör Füzyonu ve Lokalizasyon Kullanarak LiDAR Tabanlı Otonom Navigasyon



\##  Proje Özeti

Bu proje, 2B simülasyon ortamında hareket eden non-holonomic (unicycle) bir mobil robotun, gürültülü sensör koşulları altında hedefe güvenli bir şekilde ulaşmasını sağlar.



\- \*\*Robot Modeli:\*\* Diferansiyel Sürüşlü Robot Kinematiği

\- \*\*Sensörler:\*\* 2B LiDAR, IMU ve Tekerlek Enkoderi

\- \*\*Yöntemler:\*\* Genişletilmiş Kalman Filtresi (EKF) ve Yapay Potansiyel Alanlar (APF)



\##  Kurulum ve Çalıştırma



\### Gerekli Kütüphaneler

Kodu çalıştırmadan önce bilgisayarınızda Python 3 ve aşağıdaki kütüphanelerin kurulu olması gerekir:

```bash

pip install numpy matplotlib



Projeyi çalıştırmak için terminale şu komutu yazabilirsiniz:

python robot\_navigation\_project.py



\##  Elde Edilen Çıktılar

Simülasyon tamamlandığında ekranda 4 ayrı bağımsız pencerede şu grafikler açılır:

1\. \*\*Ortam Haritası \& Yol Planı:\*\* Engeller, başlangıç, hedef noktaları ve robotun rotası.

2\. \*\*Sensör Görselleştirmesi:\*\* Ham LiDAR verisi ile EKF tarafından temizlenmiş veri kıyası.

3\. \*\*Lokalizasyon Sonuçları:\*\* Zamana bağlı konum tahminlerinin gerçek koordinatlarla karşılaştırılması.

4\. \*\*Hata Analizi:\*\* Sürüş boyunca oluşan anlık konum hatası ve RMSE/MAE değerleri.



\##  Yapay Zeka Kullanım Beyanı

\- \*\*Kullanılan Araç:\*\* Gemini 

\- \*\*Kullanılan Bölümler:\*\* EKF matris yapısının doğrulanması, grafiklerin 4 ayrı pencereye bölünmesi için kod optimizasyonu ve dökümantasyon düzenlemesi.

