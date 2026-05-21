import numpy as np
import matplotlib.pyplot as plt

# 1. Ortam ve Engel Tanımlamaları (En az 10 Engel Gereksinimi)
# Her engel [x, y, radius] olarak tanımlanmıştır. Toplam 11 engel vardır.
obstacles = [
    np.array([2.0, 3.0, 0.4]), np.array([2.5, 7.5, 0.5]),
    np.array([4.5, 2.0, 0.4]), np.array([4.0, 5.0, 0.6]),
    np.array([5.0, 8.0, 0.4]), np.array([6.5, 3.5, 0.5]),
    np.array([7.0, 6.5, 0.5]), np.array([8.5, 2.0, 0.4]),
    np.array([8.5, 8.5, 0.5]), np.array([1.5, 5.0, 0.3]),
    np.array([9.0, 5.0, 0.4])
]

start_pos = np.array([0.5, 1.0, 0.0])  # x, y, theta
goal_pos = np.array([9.5, 9.0])        # x, y

# 2. Non-Holonomic Robot Simülasyon Sınıfı
class NonHolonomicRobot:
    def __init__(self, start_state):
        self.state = np.array(start_state, dtype=float)  # [x, y, theta]
        self.dt = 0.1
        
    def step(self, v, w):
        # Unicycle kinematik modeli
        self.state[0] += v * np.cos(self.state[2]) * self.dt
        self.state[1] += v * np.sin(self.state[2]) * self.dt
        self.state[2] += w * self.dt
        return self.state.copy()

    def get_lidar_and_imu_measurements(self):
        # Gerçek konuma gürültü ekleyerek sensör verisi simüle edilir
        lidar_noise = np.random.normal(0, 0.15, 2) # x, y gürültüsü
        imu_noise = np.random.normal(0, 0.05)      # theta gürültüsü
        
        z_pos = self.state[:2] + lidar_noise
        z_theta = self.state[2] + imu_noise
        return np.array([z_pos[0], z_pos[1], z_theta])

# 3. Genişletilmiş Kalman Filtresi (EKF) Sınıfı
class RobotExtendedKalmanFilter:
    def __init__(self, initial_state):
        self.X = np.array(initial_state, dtype=float)  # Tahmin edilen durum [x, y, theta]
        self.P = np.eye(3) * 0.1                        # Hata Kovaryans Matrisi
        self.Q = np.eye(3) * 0.02                        # Süreç Gürültüsü Kovaryansı
        self.R = np.eye(3) * 0.15                        # Ölçüm Gürültüsü Kovaryansı

    def predict(self, v, w, dt):
        # Durum tahmini (Kinematik model)
        self.X[0] += v * np.cos(self.X[2]) * dt
        self.X[1] += v * np.sin(self.X[2]) * dt
        self.X[2] += w * dt
        
        # Jacobian Matrisi (F)
        F = np.array([
            [1.0, 0.0, -v * np.sin(self.X[2]) * dt],
            [0.0, 1.0,  v * np.cos(self.X[2]) * dt],
            [0.0, 0.0,  1.0]
        ])
        self.P = F @ self.P @ F.T + self.Q
        return self.X.copy()

    def update(self, Z):
        # Ölçüm güncellemesi (Doğrusal gözlem modeli H = I)
        H = np.eye(3)
        Y = Z - self.X  # İnovasyon
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S) # Kalman Kazancı
        
        self.X = self.X + K @ Y
        self.P = (np.eye(3) - K @ H) @ self.P
        return self.X.copy()

# 4. Yapay Potansiyel Alanlar (APF) ile Navigasyon ve Reaktif Planlama
def compute_apf_control(current_pos, goal, obstacles):
    k_att = 0.4   # Çekim katsayısı
    k_rep = 3.0   # İtiş katsayısı
    rho_0 = 1.5   # Engel etki alanı mesafesi
    
    # Çekim kuvveti (Hedefe doğru)
    f_att = k_att * (goal - current_pos[:2])
    
    # İtiş kuvveti (Engellerden uzağa)
    f_rep = np.array([0.0, 0.0])
    for obs in obstacles:
        obs_pos = obs[:2]
        obs_rad = obs[2]
        dist_vec = current_pos[:2] - obs_pos
        dist = np.linalg.norm(dist_vec) - obs_rad
        
        if dist < rho_0 and dist > 0.01:
            rep_mag = k_rep * (1.0/dist - 1.0/rho_0) / (dist**2)
            f_rep += rep_mag * (dist_vec / np.linalg.norm(dist_vec))
            
    f_total = f_att + f_rep
    
    # Non-holonomic kontrol dönüşümü (Hız v ve Açısal Hız w)
    target_heading = np.arctan2(f_total[1], f_total[0])
    heading_error = target_heading - current_pos[2]
    
    # Açıyı [-pi, pi] aralığına normalize etme
    heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
    
    v = np.clip(np.linalg.norm(f_total), 0.0, 1.2)
    w = np.clip(3.0 * heading_error, -1.5, 1.5)
    
    return v, w

# 5. Ana Simülasyon Döngüsü
robot = NonHolonomicRobot(start_pos)
ekf = RobotExtendedKalmanFilter(start_pos)

# Veri kaydetme listeleri
true_path = []
estimated_path = []
measured_path = []
time_steps = []
errors_rmse = []

dt = 0.1
max_steps = 350

print("Simülasyon başlatıldı, robot hedefe ilerliyor...")

for step in range(max_steps):
    curr_state = robot.state
    true_path.append(curr_state.copy())
    
    # Hedefe ulaşıldı mı kontrolü
    if np.linalg.norm(curr_state[:2] - goal_pos) < 0.3:
        print(f"Hedefe {step*dt:.1f} saniyede başarıyla ulaşıldı!")
        break
        
    # Kontrol sinyallerini hesaplama (APF)
    v, w = compute_apf_control(curr_state, goal_pos, obstacles)
    
    # Robotu hareket ettir (Ground Truth)
    robot.step(v, w)
    
    # EKF Tahmin (Predict) Adımı
    ekf.predict(v, w, dt)
    
    # Sensörlerden gürültülü veri al
    z = robot.get_lidar_and_imu_measurements()
    measured_path.append(z.copy())
    
    # EKF Güncelleme (Update) Adımı
    est_state = ekf.update(z)
    estimated_path.append(est_state.copy())
    
    # Hata Analizi (Anlık Konum Hatası)
    pos_error = np.linalg.norm(curr_state[:2] - est_state[:2])
    errors_rmse.append(pos_error)
    time_steps.append(step * dt)

# Listeleri numpy dizilerine dönüştürme
true_path = np.array(true_path)
estimated_path = np.array(estimated_path)
measured_path = np.array(measured_path)
time_steps = np.array(time_steps)
errors_rmse = np.array(errors_rmse)

# Ortalama Hata Hesaplama (MAE & RMSE)
mae_val = np.mean(errors_rmse)
rmse_val = np.sqrt(np.mean(errors_rmse**2))

# ==========================================
# 6. GRAFİK ÇIKTILARININ OLUŞTURULMASI 
# ==========================================

# --- PENCERE 1: Ortam Haritası ve Robot Yol Planı ---
plt.figure(figsize=(8, 6))  
for i, obs in enumerate(obstacles):
    circle = plt.Circle((obs[0], obs[1]), obs[2], color='gray', alpha=0.7, label='Engel' if i==0 else "")
    plt.gca().add_patch(circle)

plt.plot(true_path[:, 0], true_path[:, 1], 'g-', linewidth=2.5, label='Gerçek Yol (Ground Truth)')
plt.plot(estimated_path[:, 0], estimated_path[:, 1], 'r--', linewidth=2, label='Tahmin Edilen Yol (EKF)')
plt.scatter(start_pos[0], start_pos[1], color='blue', s=150, marker='o', zorder=5, label='Başlangıç Noktası')
plt.scatter(goal_pos[0], goal_pos[1], color='magenta', s=150, marker='X', zorder=5, label='Hedef Noktası')

plt.title("6.1 & 6.2 Ortam Haritası ve Robot Yol Planı ")
plt.xlabel("X Konumu (metre) ")
plt.ylabel("Y Konumu (metre) ")
plt.xlim(0, 10)
plt.ylim(0, 10)
plt.grid(True)
plt.legend(loc='lower right')


# --- PENCERE 2: Sensör Görselleştirmesi (LiDAR Ham / Filtrelenmiş) ---
plt.figure(figsize=(8, 6))  # İkinci bağımsız pencere
plt.scatter(measured_path[:, 0], measured_path[:, 1], color='orange', s=10, alpha=0.6, label='Gürültülü LiDAR/IMU Verisi (Ham)')
plt.plot(estimated_path[:, 0], estimated_path[:, 1], 'r-', linewidth=2, label='Filtrelenmiş Durum (EKF Tahmini)')
plt.title("6.3 Sensör Verisi Görselleştirmesi ")
plt.xlabel("X Konumu (metre) ")
plt.ylabel("Y Konumu (metre) ")
plt.xlim(0, 10)
plt.ylim(0, 10)
plt.grid(True)
plt.legend()


# --- PENCERE 3: Lokalizasyon Zaman Serisi Karşılaştırması ---
plt.figure(figsize=(8, 6))  # Üçüncü bağımsız pencere
plt.plot(time_steps, true_path[:, 0], 'g-', label='Gerçek X')
plt.plot(time_steps, estimated_path[:, 0], 'r--', label='Tahmin X (EKF)')
plt.plot(time_steps, true_path[:, 1], 'b-', label='Gerçek Y')
plt.plot(time_steps, estimated_path[:, 1], 'c--', label='Tahmin Y (EKF)')
plt.title("6.4 Lokalizasyon Sonuçları (Zaman Serisi) ")
plt.xlabel("Zaman (saniye) ")
plt.ylabel("Konum Koordinatları (metre) ")
plt.grid(True)
plt.legend()


# --- PENCERE 4: Hata Analizi (Konum Hatası & RMSE/MAE) ---
plt.figure(figsize=(8, 6))  # Dördüncü bağımsız pencere
plt.plot(time_steps, errors_rmse, color='purple', linewidth=2, label='Anlık Konum Hatası')
plt.axhline(y=rmse_val, color='darkred', linestyle=':', linewidth=2, label=f'Toplam RMSE: {rmse_val:.3f} m ')
plt.axhline(y=mae_val, color='darkorange', linestyle='-.', linewidth=2, label=f'Toplam MAE: {mae_val:.3f} m ')
plt.title("6.5 Zaman Boyunca Konum Hatası ve Analiz ")
plt.xlabel("Zaman (saniye) ")
plt.ylabel("Hata Miktarı (metre) ")
plt.grid(True)
plt.legend()

# Tüm pencereleri ekranda gösterme komutu
print("4 ayrı grafik penceresi başarıyla oluşturuldu. Gösteriliyor...")
plt.show()

