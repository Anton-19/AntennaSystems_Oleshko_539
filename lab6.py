import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv
from scipy.signal import find_peaks
from scipy.optimize import brentq

# Вихідні дані
lam = 3.1e-2      # Довжина хвилі, м (3.1 см)
D = 0.7           # Діаметр дзеркала, м
f = 0.4           # Фокусна відстань, м

# Покрокові розрахунки за методичкою
k = 2 * np.pi / lam                 # Хвильове число, рад/м
R0 = D / 2                          # Радіус дзеркала, м
p = 2 * f                           # Подвоєна фокусна відстань, м
v = 3.5 * (R0 / p)                  # Параметр v
norm_factor = 0.74 * (jv(1, v) / v) + 0.13

print("ПОКРОКОВІ РОЗРАХУНКИ (ВАРІАНТ 12)")
print(f"1. k  = {k:.3f} рад/м")
print(f"2. R0 = {R0:.3f} м")
print(f"3. p  = {p:.3f} м")
print(f"4. v  = {v:.5f}")
print(f"5. Нормуючий множник = {norm_factor:.5f}\n")


def calc_patterns(theta_rad):
    th_arr = np.atleast_1d(theta_rad)
    u = k * R0 * np.sin(th_arr)
    FH = np.zeros_like(u, dtype=float)
    FE = np.zeros_like(u, dtype=float)
    a = 1.5 * v

    for i, (th, ui) in enumerate(zip(th_arr, u)):
        if np.isclose(ui, 0.0, atol=1e-9):
            t1 = 0.74 * (jv(1, v) / v)
            t2 = 0.26 * 0.5
            t3 = 0.0
        else:
            if np.isclose(ui, v, atol=1e-7):
                t1 = 0.74 * 0.5 * (jv(0, v)**2 + jv(1, v)**2)
            else:
                num1 = v * jv(1, v) * jv(0, ui) - ui * jv(1, ui) * jv(0, v)
                t1 = 0.74 * num1 / (v**2 - ui**2)

            t2 = 0.26 * (jv(1, ui) / ui)

            if np.isclose(ui, a, atol=1e-7):
                lim3 = 0.5 * (
                    jv(1, a)**2
                    - jv(0, a) * jv(2, a)
                    - (2.0 / a) * jv(1, a) * jv(2, a)
                )
                t3 = 0.25 * lim3
            else:
                num3 = ui * jv(1, ui) * jv(2, a) - a * jv(1, a) * jv(2, ui)
                t3 = 0.25 * num3 / (a**2 - ui**2)

        cos2 = np.cos(th / 2.0)**2
        FH[i] = cos2 * (t1 + t2 - t3) / norm_factor
        FE[i] = cos2 * (t1 + t2 + t3) / norm_factor

    # Повертаємо знакові значення ДС
    if np.ndim(theta_rad) == 0:
        return float(FH[0]), float(FE[0])
    return FH, FE


def calc_FH(th):
    return calc_patterns(th)[0]


def calc_FE(th):
    return calc_patterns(th)[1]


def get_zeros(vals, func, th_rad):
    sign_changes = np.where(np.diff(np.sign(vals)) != 0)[0]
    zeros_deg = []
    for idx in sign_changes:
        z_rad = brentq(func, th_rad[idx], th_rad[idx + 1])
        zeros_deg.append(np.degrees(z_rad))
    return np.array(zeros_deg)


# Розрахунок ДС у межах [0°, +90°]
theta_deg = np.linspace(0, 90, 90001)
theta_rad = np.radians(theta_deg)
FH, FE = calc_patterns(theta_rad)

# Точний пошук рівня половинної потужності (0.707)
idx_H = np.where(FH < 0.707)[0][0]
idx_E = np.where(FE < 0.707)[0][0]
tH_r = np.degrees(brentq(lambda th: calc_FH(th) - 0.707,
                         theta_rad[idx_H - 1], theta_rad[idx_H]))
tE_r = np.degrees(brentq(lambda th: calc_FE(th) - 0.707,
                         theta_rad[idx_E - 1], theta_rad[idx_E]))

# Пошук УСІХ нулів та УСІХ максимумів бічних пелюсток
zeros_H_deg = get_zeros(FH, calc_FH, theta_rad)
zeros_E_deg = get_zeros(FE, calc_FE, theta_rad)
max_H, _ = find_peaks(np.abs(FH), prominence=1e-6)
max_E, _ = find_peaks(np.abs(FE), prominence=1e-6)

# Лише додатні максимуми (вище нуля) для відображення на декартовому графіку
max_H_pos = max_H[FH[max_H] > 0]
max_E_pos = max_E[FE[max_E] > 0]

# Найбільший максимум бічних пелюсток за модулем (1-ша БП)
sll1_H = np.abs(FH[max_H[0]])
sll1_E = np.abs(FE[max_E[0]])

print("=== ХАРАКТЕРИСТИКИ ДС ===")
print(f"Площина H: θ_0.707 = {tH_r:.2f}°, ширина 2θ_0.707 = {2*tH_r:.2f}°, "
      f"макс. 1-ї БП = {sll1_H:.4f} ({20*np.log10(sll1_H):.2f} дБ)")
print(f"Площина E: θ_0.707 = {tE_r:.2f}°, ширина 2θ_0.707 = {2*tE_r:.2f}°, "
      f"макс. 1-ї БП = {sll1_E:.4f} ({20*np.log10(sll1_E):.2f} дБ)\n")

print("=== ТАБЛИЦЯ 1 (ПЕРШІ 5 НУЛІВ ТА ПЕРШІ 5 БП) ===")
print("E-площина:")
print("  Нулі θ_min (°):      ", ", ".join(f"{z:.2f}°" for z in zeros_E_deg[:5]))
print("  Максимуми БП (°):    ", ", ".join(f"{theta_deg[i]:.2f}°" for i in max_E[:5]))
print("  Рівні |F_E(θ_max)|:  ", ", ".join(f"{np.abs(FE[i]):.3f}" for i in max_E[:5]))
print("H-площина:")
print("  Нулі θ_min (°):      ", ", ".join(f"{z:.2f}°" for z in zeros_H_deg[:5]))
print("  Максимуми БП (°):    ", ", ".join(f"{theta_deg[i]:.2f}°" for i in max_H[:5]))
print("  Рівні |F_H(θ_max)|:  ", ", ".join(f"{np.abs(FH[i]):.3f}" for i in max_H[:5]))

# Декартова система координат
fig, ax = plt.subplots(figsize=(14, 6))
ax.axhline(0, color='black', linewidth=0.9, alpha=0.6)
ax.plot(theta_deg, FH, label='$F_H(\\theta)$', color='tab:blue', linewidth=1.8)
ax.plot(theta_deg, FE, label='$F_E(\\theta)$', color='tab:orange', linewidth=1.8)

# Маркери всіх нулів та лише додатніх максимумів БП (вище нуля)
ax.plot(theta_deg[max_H_pos], FH[max_H_pos], 's', color='firebrick',
        markersize=5, label='Максимуми H')
ax.plot(zeros_H_deg, np.zeros_like(zeros_H_deg), 'o', color='black',
        markersize=5, label='Нулі H')
ax.plot(theta_deg[max_E_pos], FE[max_E_pos], '^', color='tab:orange',
        markersize=6, label='Максимуми E')
ax.plot(zeros_E_deg, np.zeros_like(zeros_E_deg), 'x', color='tab:orange',
        markersize=6, label='Нулі E')

# Точки рівня 0.707
ax.plot([tH_r], [0.707], 'o', markerfacecolor='none', markeredgecolor='tab:blue',
        markersize=8, label=f'Рівень 0.707 H ({tH_r:.2f}°, 2θ={2*tH_r:.2f}°)')
ax.plot([tE_r], [0.707], 'o', color='tab:orange',
        markersize=5, label=f'Рівень 0.707 E ({tE_r:.2f}°, 2θ={2*tE_r:.2f}°)')
ax.plot([0, max(tH_r, tE_r)], [0.707, 0.707], 'k-', linewidth=0.8)

ax.set_title('Діаграма спрямованості дзеркальної антени (Варіант 12)', fontsize=12)
ax.set_xlabel('Кут $\\theta$, °')
ax.set_ylabel('Нормована ДС $F(\\theta)$')
ax.set_xlim([0, 90])
ax.set_ylim([-0.16, 1.05])
ax.set_xticks(np.arange(0, 91, 5))
ax.set_yticks(np.arange(-0.1, 1.05, 0.1))
ax.grid(True, linestyle='-', alpha=0.35)

# Збільшена вставка для головної та перших бічних пелюсток [0°..14°]
ax_ins = ax.inset_axes([0.36, 0.28, 0.60, 0.66])
ax_ins.axhline(0, color='black', linewidth=0.8, alpha=0.6)
ax_ins.plot(theta_deg, FH, color='tab:blue', linewidth=1.8)
ax_ins.plot(theta_deg, FE, color='tab:orange', linewidth=1.8)
ax_ins.plot(theta_deg[max_H_pos], FH[max_H_pos], 's', color='firebrick', markersize=5)
ax_ins.plot(zeros_H_deg, np.zeros_like(zeros_H_deg), 'o', color='black', markersize=5)
ax_ins.plot(theta_deg[max_E_pos], FE[max_E_pos], '^', color='tab:orange', markersize=6)
ax_ins.plot(zeros_E_deg, np.zeros_like(zeros_E_deg), 'x', color='darkorange', markersize=6)
ax_ins.plot([tH_r], [0.707], 'o', markerfacecolor='none',
            markeredgecolor='tab:blue', markersize=8)
ax_ins.plot([tE_r], [0.707], 'o', color='tab:orange', markersize=5)
ax_ins.plot([0, max(tH_r, tE_r)], [0.707, 0.707], 'k--', linewidth=0.9)
ax_ins.vlines([tH_r, tE_r], 0, 0.707, colors=['tab:blue', 'tab:orange'],
              linestyles=':', linewidth=1.0)
ax_ins.set_xlim(0, 14)
ax_ins.set_ylim(-0.16, 1.05)
ax_ins.set_xticks(np.arange(0, 15, 1))
ax_ins.set_yticks(np.arange(-0.1, 1.05, 0.2))
ax_ins.grid(True, linestyle='--', alpha=0.4)
ax_ins.set_title('Головна та перші бічні пелюстки (0° – 14°)', fontsize=10)

ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9)
plt.tight_layout()
plt.savefig('cartesian_patterns_lab6.png', dpi=300, bbox_inches='tight')
plt.show()

# Полярна система координат
theta_p_deg = np.linspace(-90, 90, 18001)
theta_p_rad = np.radians(theta_p_deg)
FH_p, FE_p = calc_patterns(theta_p_rad)

plt.figure(figsize=(8, 7))
ax_p = plt.subplot(111, polar=True)
ax_p.plot(theta_p_rad, np.abs(FH_p), label='$|F_H(\\theta)|$',
          color='tab:blue', linewidth=2.0)
ax_p.plot(theta_p_rad, np.abs(FE_p), label='$|F_E(\\theta)|$',
          color='tab:orange', linestyle='--', linewidth=1.8)

# Точки рівня 0.707
ax_p.plot([np.radians(tH_r), np.radians(-tH_r)], [0.707, 0.707], 'o',
          markerfacecolor='none', markeredgecolor='tab:blue', markersize=7,
          label='Рівень 0.707 $F_H$')
ax_p.plot([np.radians(tE_r), np.radians(-tE_r)], [0.707, 0.707], 'o',
          color='tab:orange', markersize=4, label='Рівень 0.707 $F_E$')

# Усі максимуми бічних пелюсток
pH_all = np.concatenate([theta_deg[max_H], -theta_deg[max_H]])
vH_all = np.concatenate([np.abs(FH[max_H]), np.abs(FH[max_H])])
pE_all = np.concatenate([theta_deg[max_E], -theta_deg[max_E]])
vE_all = np.concatenate([np.abs(FE[max_E]), np.abs(FE[max_E])])

ax_p.plot(np.radians(pH_all), vH_all, 's',
          color='firebrick', markersize=4, label='Макс. БП $F_H$')
ax_p.plot(np.radians(pE_all), vE_all, '^',
          color='tab:orange', markersize=5, label='Макс. БП $F_E$')

# Нулі ДС (усі в центрі координат r = 0)
ax_p.plot([0], [0], 'o', color='black', markersize=5, label='Нулі $F_H, F_E$')

ax_p.set_theta_zero_location("N")
ax_p.set_theta_direction(-1)
ax_p.set_thetamin(-90)
ax_p.set_thetamax(90)
ax_p.set_rlim(0, 1.05)
ax_p.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax_p.set_title('Радіальна ДС ДЗА в площинах E та H (Варіант 12)', pad=15, fontsize=12)
ax_p.legend(loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=9)
plt.savefig('polar_patterns_lab6.png', dpi=300, bbox_inches='tight')
plt.show()