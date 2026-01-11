# AVM Müşteri Segmentasyonu ve Kümeleme Analizi 🛒

Bu proje, bir AVM yönetiminin pazarlama stratejilerini optimize etmek amacıyla, makine öğrenmesi yöntemlerini kullanarak müşteri segmentasyonu yapmasını konu alır.

## 🎯 Projenin Amacı (Business Problem)

Bir alışveriş merkezi, müşterilerinin **Yıllık Gelir** ve **Harcama Skoru** verilerine dayanarak onları belirli gruplara ayırmak istemektedir. Bu segmentasyon sayesinde:

- Pazarlama bütçesi daha verimli kullanılacak,
- Her müşteri grubuna özel kampanyalar (VIP, İndirim odaklı vb.) düzenlenebilecek,
- Müşteri memnuniyeti ve satışlar artırılacaktır.

## 🛠️ Kullanılan Teknolojiler ve Kütüphaneler

- **Python 3.x**
- **Pandas:** Veri manipülasyonu ve analizi.
- **Matplotlib:** Veri görselleştirme.
- **Scikit-Learn:** K-Means algoritması ve modelleme.

## 📊 Kullanılan Yöntemler

### 1. Veri Ön İşleme

Veri seti `Mall_Customers.csv` dosyasından okunmuş, ilgili öznitelikler (Annual Income, Spending Score) seçilerek analize hazırlanmıştır.

### 2. Dirsek Yöntemi (Elbow Method)

Optimum küme sayısını belirlemek için WCSS (Within-Cluster Sum of Square) değerleri hesaplanmıştır. Grafikteki kırılma noktasına göre en uygun küme sayısının **K=5** olduğu tespit edilmiştir.

![Dirsek Yöntemi Grafiği](images/elbow_method.png)
_(Not: Bu resmi reponuza 'images' klasörüne yükleyip buraya linkleyebilirsiniz)_

### 3. K-Means Kümeleme Algoritması

Belirlenen 5 küme için K-Means algoritması çalıştırılmış ve her müşteri bir segmente atanmıştır.

## 📈 Sonuçlar ve Müşteri Profilleri

Analiz sonucunda müşteriler 5 ana gruba ayrılmıştır:

1.  **Cimriler (Tutumlu Grup):** Yıllık geliri yüksek ancak harcama skoru düşüktür.
2.  **Ortalama Müşteriler (Standart):** Gelir ve harcama dengesi ortalamadır.
3.  **Hedef Kitle (VIP):** Yıllık geliri yüksek ve harcama skoru yüksektir. AVM'nin en değerli grubudur.
4.  **Savurganlar:** Yıllık geliri düşük olmasına rağmen harcama skoru yüksektir.
5.  **Ekonomik Grup:** Yıllık geliri düşük ve harcama skoru düşüktür.

![Kümeleme Sonuçları](images/clusters.png)
_(Not: Renkli scatter plot grafiğini buraya ekleyebilirsiniz)_

## 🚀 Kurulum ve Çalıştırma

Projeyi bilgisayarınıza klonlayın:

    git clone https://github.com/enesdolgun10/Musteri-Segmentasyonu.git

Gerekli kütüphaneleri yükleyin:

    pip install -r requirements.txt

Kodu çalıştırın:

    python customerSegmentation.py

## 📄 Rapor

Projenin detaylı teknik raporuna [buradan](ML_EnesDolgun_Rapor.pdf) ulaşabilirsiniz.

---

**Geliştirici:** Enes Dolgun
