import numpy as np
import pygame

# ============================================================
# Live 2D flow simulation with Lattice Boltzmann Method (D2Q9)
# Visualization via Pygame
# ============================================================

# -----------------------------
# Simulation parameters
# -----------------------------
NX = 200
NY = 100
SCALE = 6                  # pixel size per grid cell
TAU = 0.58                 # relaxation time (> 0.5)
U_IN = 0.16                # inlet velocity
STEPS_PER_FRAME = 3

WINDOW_WIDTH = NX * SCALE
WINDOW_HEIGHT = NY * SCALE

# -----------------------------
# D2Q9 model constants
# -----------------------------
C = np.array([
    [0, 0],    # 0 rest
    [1, 0],    # 1 east
    [0, 1],    # 2 north
    [-1, 0],   # 3 west
    [0, -1],   # 4 south
    [1, 1],    # 5 northeast
    [-1, 1],   # 6 northwest
    [-1, -1],  # 7 southwest
    [1, -1],   # 8 southeast
], dtype=int)

W = np.array([
    4/9,
    1/9, 1/9, 1/9, 1/9,
    1/36, 1/36, 1/36, 1/36
])

OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

# -----------------------------
# Pygame setup
# -----------------------------
pygame.init()
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("2D Windkanal / Strömungssimulation")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 18)

# -----------------------------
# Obstacle mask
# -----------------------------
obstacle = np.zeros((NY, NX), dtype=bool)
obstacle[0, :] = True
obstacle[-1, :] = True

# Example obstacle at start
obstacle[40:60, 60:90] = True

# -----------------------------
# Initial fields
# -----------------------------
rho = np.ones((NY, NX))
ux = np.full((NY, NX), U_IN)
uy = np.zeros((NY, NX))

ux[obstacle] = 0.0
uy[obstacle] = 0.0

def equilibrium(rho, ux, uy):
    """
    D2Q9 equilibrium distribution.
    Returns array of shape (9, NY, NX).
    """
    u2 = ux**2 + uy**2
    feq = np.zeros((9, NY, NX), dtype=np.float64)

    for i in range(9):
        cu = 3.0 * (C[i, 0] * ux + C[i, 1] * uy)
        feq[i] = W[i] * rho * (1.0 + cu + 0.5 * cu**2 - 1.5 * u2)

    return feq

f = equilibrium(rho, ux, uy)

# -----------------------------
# Simulation functions
# -----------------------------
def macroscopic(f):
    rho = np.sum(f, axis=0)

    ux = np.zeros_like(rho)
    uy = np.zeros_like(rho)

    for i in range(9):
        ux += C[i, 0] * f[i]
        uy += C[i, 1] * f[i]

    # avoid division by zero
    rho_safe = np.where(rho <= 1e-12, 1e-12, rho)
    ux /= rho_safe
    uy /= rho_safe

    ux[obstacle] = 0.0
    uy[obstacle] = 0.0

    return rho, ux, uy

def stream(f):
    f_streamed = np.empty_like(f)
    for i in range(9):
        # axis 0 = y, axis 1 = x
        f_streamed[i] = np.roll(f[i], shift=(C[i, 1], C[i, 0]), axis=(0, 1))
    return f_streamed

def apply_bounce_back(f):
    """
    Bounce-back at obstacle cells.
    """
    f_new = f.copy()
    for i in range(9):
        f_new[i, obstacle] = f[OPP[i], obstacle]
    return f_new

def apply_inlet(f):
    """
    Zou/He style inlet on left boundary:
    prescribe ux = U_IN, uy = 0.
    """
    x = 0
    ux_left = U_IN
    uy_left = 0.0

    # skip top/bottom wall cells
    y_slice = slice(1, NY - 1)

    rho_left = (
        f[0, y_slice, x] + f[2, y_slice, x] + f[4, y_slice, x]
        + 2.0 * (f[3, y_slice, x] + f[6, y_slice, x] + f[7, y_slice, x])
    ) / (1.0 - ux_left)

    f[1, y_slice, x] = f[3, y_slice, x] + (2.0 / 3.0) * rho_left * ux_left
    f[5, y_slice, x] = (
        f[7, y_slice, x]
        + 0.5 * (f[4, y_slice, x] - f[2, y_slice, x])
        + (1.0 / 6.0) * rho_left * ux_left
    )
    f[8, y_slice, x] = (
        f[6, y_slice, x]
        + 0.5 * (f[2, y_slice, x] - f[4, y_slice, x])
        + (1.0 / 6.0) * rho_left * ux_left
    )

    return f

def apply_outlet(f):
    """
    Simple outflow:
    copy second-last column into last column.
    """
    f[:, 1:-1, -1] = f[:, 1:-1, -2]
    return f

def step(f):
    rho, ux, uy = macroscopic(f)
    feq = equilibrium(rho, ux, uy)

    # collision
    f = f - (1.0 / TAU) * (f - feq)

    # streaming
    f = stream(f)

    # boundaries
    f = apply_bounce_back(f)
    f = apply_inlet(f)
    f = apply_outlet(f)

    return f

def compute_vorticity(ux, uy):
    """
    omega = d(uy)/dx - d(ux)/dy
    """
    duy_dx = np.gradient(uy, axis=1)
    dux_dy = np.gradient(ux, axis=0)
    return duy_dx - dux_dy

# -----------------------------
# Drawing helpers
# -----------------------------
def speed_to_rgb(speed, obstacle_mask):
    """
    Map speed to RGB image.
    Blue -> green -> yellow -> red.
    """
    s = speed.copy()
    s[obstacle_mask] = 0.0

    smax = max(0.12, np.percentile(s[~obstacle_mask], 99) if np.any(~obstacle_mask) else 0.12)
    s = np.clip(s / smax, 0.0, 1.0)

    r = np.clip(4.0 * s - 1.5, 0.0, 1.0)
    g = np.clip(4.0 * np.abs(s - 0.5) - 1.0, 0.0, 1.0)
    g = 1.0 - g
    b = np.clip(1.5 - 4.0 * s, 0.0, 1.0)

    img = np.stack([r, g, b], axis=-1)
    img[obstacle_mask] = np.array([0.0, 0.0, 0.0])

    return (255 * img).astype(np.uint8)

def vorticity_to_rgb(vort, obstacle_mask):
    """
    Negative vorticity = blue, positive = red, near zero = white.
    """
    v = vort.copy()
    v[obstacle_mask] = 0.0

    vmax = max(0.02, np.percentile(np.abs(v[~obstacle_mask]), 99) if np.any(~obstacle_mask) else 0.02)
    v = np.clip(v / vmax, -1.0, 1.0)

    img = np.ones((NY, NX, 3), dtype=np.float64)

    pos = v > 0
    neg = v < 0

    # positive -> red
    img[pos, 1] = 1.0 - v[pos]
    img[pos, 2] = 1.0 - v[pos]

    # negative -> blue
    img[neg, 0] = 1.0 + v[neg]
    img[neg, 1] = 1.0 + v[neg]

    img[obstacle_mask] = np.array([0.0, 0.0, 0.0])

    return (255 * img).astype(np.uint8)

def draw_array(screen, rgb_array):
    """
    Draw RGB array of shape (NY, NX, 3) to pygame window.
    Pygame expects (width, height, 3), so we swap axes.
    """
    surface = pygame.surfarray.make_surface(np.swapaxes(rgb_array, 0, 1))
    if SCALE != 1:
        surface = pygame.transform.scale(surface, (WINDOW_WIDTH, WINDOW_HEIGHT))
    screen.blit(surface, (0, 0))

def draw_text(screen, text, x, y, color=(255, 255, 255)):
    txt = font.render(text, True, color)
    screen.blit(txt, (x, y))

def paint_obstacle(mx, my, radius=3, erase=False):
    """
    Paint or erase obstacle with mouse.
    Mouse coordinates are in pixels, convert to grid coordinates.
    """
    gx = mx // SCALE
    gy = my // SCALE

    for j in range(max(1, gy - radius), min(NY - 1, gy + radius + 1)):
        for i in range(max(1, gx - radius), min(NX - 1, gx + radius + 1)):
            if (i - gx)**2 + (j - gy)**2 <= radius**2:
                obstacle[j, i] = not erase

# -----------------------------
# Main loop
# -----------------------------
running = True
show_vorticity = False
paused = False

while running:
    # ---- events ----
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_c:
                obstacle[:, :] = False
                obstacle[0, :] = True
                obstacle[-1, :] = True
                f = equilibrium(np.ones((NY, NX)),
                                np.full((NY, NX), U_IN),
                                np.zeros((NY, NX)))
            elif event.key == pygame.K_v:
                show_vorticity = not show_vorticity
            elif event.key == pygame.K_SPACE:
                paused = not paused

    # mouse painting
    mouse_buttons = pygame.mouse.get_pressed()
    mx, my = pygame.mouse.get_pos()

    if mouse_buttons[0]:
        paint_obstacle(mx, my, radius=3, erase=False)

    if mouse_buttons[2]:
        paint_obstacle(mx, my, radius=3, erase=True)

    # ---- simulation ----
    if not paused:
        for _ in range(STEPS_PER_FRAME):
            f = step(f)

    rho, ux, uy = macroscopic(f)
    speed = np.sqrt(ux**2 + uy**2)
    vort = compute_vorticity(ux, uy)

    # ---- visualization ----
    if show_vorticity:
        rgb = vorticity_to_rgb(vort, obstacle)
        mode_text = "Anzeige: Wirbelstärke"
    else:
        rgb = speed_to_rgb(speed, obstacle)
        mode_text = "Anzeige: Geschwindigkeit"

    draw_array(screen, rgb)

    # overlay info
    draw_text(screen, "Linke Maus: Hindernis malen", 10, 10)
    draw_text(screen, "Rechte Maus: löschen", 10, 30)
    draw_text(screen, "C: reset   V: Anzeige wechseln   SPACE: Pause   ESC: Ende", 10, 50)
    draw_text(screen, mode_text, 10, 75)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()