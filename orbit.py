import pygame
import math
import random
import numpy as np
from numba import njit

# --- Konfigurasi ---
WIDTH, HEIGHT = 1200, 800
NUM_PARTICLES = 20000 
DT = 0.1
G_MASS = 3000.0       
FOV = 300.0            

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Simulasi Gravitasi 3D - Deep Space")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Consolas", 18)

center_x, center_y = WIDTH // 2, HEIGHT // 2

# ==========================================
# --- GENERATE BACKGROUND LUAR ANGKASA ---
# ==========================================
# Kita buat satu kanvas statis agar tidak membebani FPS saat simulasi berjalan
space_bg = pygame.Surface((WIDTH, HEIGHT))
space_bg.fill((5, 5, 12)) # Warna dasar biru sangat gelap

# 1. Membuat efek Gas Antarbintang (Nebula)
# Menggunakan lingkaran transparan berlapis untuk efek awan gas kosmik
for _ in range(25): # Jumlah awan gas
    # Bikin kanvas sementara yang mendukung transparansi (Alpha)
    gas_layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    
    # Pilihan warna gas: Ungu redup, Biru tua, atau Merah muda pudar
    color = random.choice([
        (40, 20, 60, 8),   
        (15, 30, 60, 10),  
        (50, 20, 40, 6)    
    ])
    
    cx = random.randint(0, WIDTH)
    cy = random.randint(0, HEIGHT)
    
    # Bikin gradien kasar dengan menggambar beberapa lingkaran mengecil
    for radius in range(random.randint(150, 400), 50, -30):
        pygame.draw.circle(gas_layer, color, (cx, cy), radius)
        
    space_bg.blit(gas_layer, (0, 0))

# 2. Membuat Bintang Statis
for _ in range(400): # Jumlah bintang di latar belakang
    bx = random.randint(0, WIDTH)
    by = random.randint(0, HEIGHT)
    brightness = random.randint(80, 255) # Tingkat keterangan bintang acak
    
    # Warna bintang bervariasi (putih, sedikit kebiruan, sedikit kekuningan)
    star_color = random.choice([
        (brightness, brightness, brightness), 
        (brightness-20, brightness-20, brightness), 
        (brightness, brightness, brightness-40)
    ])
    
    # Ukuran bintang acak dari titik kecil hingga sedikit lebih besar
    pygame.draw.circle(space_bg, star_color, (bx, by), random.uniform(0.5, 1.5))
# ==========================================

# --- Inisialisasi Data Array 3D ---
pos_x = np.zeros(NUM_PARTICLES, dtype=np.float64)
pos_y = np.zeros(NUM_PARTICLES, dtype=np.float64)
pos_z = np.zeros(NUM_PARTICLES, dtype=np.float64)
vel_x = np.zeros(NUM_PARTICLES, dtype=np.float64)
vel_y = np.zeros(NUM_PARTICLES, dtype=np.float64)
vel_z = np.zeros(NUM_PARTICLES, dtype=np.float64)

TILT_ANGLE = math.radians(60) 

for i in range(NUM_PARTICLES):
    angle = random.uniform(0, 2 * math.pi)
    dist = math.sqrt(random.uniform(0.02, 1.0)) * 400
    
    px = math.cos(angle) * dist
    py = math.sin(angle) * dist
    pz = random.uniform(-15, 15) 
    
    v_orbit = math.sqrt(G_MASS / dist)
    vx = -math.sin(angle) * v_orbit
    vy = math.cos(angle) * v_orbit
    vz = random.uniform(-0.5, 0.5)
    
    pos_x[i] = px
    pos_y[i] = py * math.cos(TILT_ANGLE) - pz * math.sin(TILT_ANGLE)
    pos_z[i] = py * math.sin(TILT_ANGLE) + pz * math.cos(TILT_ANGLE)
    
    vel_x[i] = vx
    vel_y[i] = vy * math.cos(TILT_ANGLE) - vz * math.sin(TILT_ANGLE)
    vel_z[i] = vy * math.sin(TILT_ANGLE) + vz * math.cos(TILT_ANGLE)

# --- Fisika 3D ---
@njit(fastmath=True)
def update_physics_3d(x, y, z, vx, vy, vz, gm, dt, mx, my, mz):
    for i in range(len(x)):
        dist_sq = x[i]**2 + y[i]**2 + z[i]**2
        if dist_sq < 100: dist_sq = 100 
        dist = math.sqrt(dist_sq)
        
        force = gm / dist_sq
        vx[i] -= force * (x[i] / dist) * dt
        vy[i] -= force * (y[i] / dist) * dt
        vz[i] -= force * (z[i] / dist) * dt
        
        mdx = mx - x[i]
        mdy = my - y[i]
        mdz = mz - z[i]
        mdist_sq = mdx**2 + mdy**2 + mdz**2
        if mdist_sq < 100: mdist_sq = 100
        mdist = math.sqrt(mdist_sq)
        
        mforce = (gm * 1.5) / mdist_sq
        vx[i] += mforce * (mdx / mdist) * dt
        vy[i] += mforce * (mdy / mdist) * dt
        vz[i] += mforce * (mdz / mdist) * dt
        
        x[i] += vx[i] * dt
        y[i] += vy[i] * dt
        z[i] += vz[i] * dt
        
    return x, y, z, vx, vy, vz

# --- Loop Utama ---
running = True
cam_z = 400.0 

while running:
    # PERUBAHAN: Sekarang kita menempelkan gambar latar kosmik, bukan warna solid
    screen.blit(space_bg, (0, 0))
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            
    mouse_x, mouse_y = pygame.mouse.get_pos()
    
    world_mx = mouse_x - center_x
    world_my = mouse_y - center_y
    world_mz = 0.0 
    
    update_physics_3d(pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, G_MASS, DT, world_mx, world_my, world_mz)
    
    z_shifted = pos_z + cam_z 
    valid_z = z_shifted > 0.1
    
    factor = FOV / z_shifted
    screen_x = (center_x + pos_x * factor).astype(np.int32)
    screen_y = (center_y + pos_y * factor).astype(np.int32)
    
    pixel_array = pygame.surfarray.pixels2d(screen)
    particle_color = screen.map_rgb((210, 220, 255))
    
    in_screen = (screen_x >= 0) & (screen_x < WIDTH) & (screen_y >= 0) & (screen_y < HEIGHT) & valid_z
    pixel_array[screen_x[in_screen], screen_y[in_screen]] = particle_color
    
    del pixel_array
    
    # Render UI & Pusat Gravitasi
    pygame.draw.circle(screen, (255, 230, 80), (center_x, center_y), 8) # Bintang Pusat
    
    # Bikin kursor lebih keren (hollow circle)
    pygame.draw.circle(screen, (200, 200, 255), (mouse_x, mouse_y), 6, 1) 
    
    fps_text = font.render(f"Fps : {int(clock.get_fps())}", True, (255, 255, 255))
    screen.blit(fps_text, (20, 20))
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()