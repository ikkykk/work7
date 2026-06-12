import taichi as ti

ti.init(arch=ti.gpu)

# 模拟参数
GRID_SIZE = 20
NUM_PARTICLES = GRID_SIZE * GRID_SIZE
NUM_SPRINGS = 2 * (GRID_SIZE - 1) * GRID_SIZE + 2 * (GRID_SIZE - 1) * (GRID_SIZE - 1)

# 物理参数
REST_LENGTH = 0.05
STIFFNESS = 1000.0
DAMPING = 5.0
GRAVITY = -9.8
MASS = 0.1
DT = 0.001
MAX_VELOCITY = 10.0
IMPLICIT_ITERATIONS = 5

# 质点状态
positions = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
velocities = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
forces = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
fixed = ti.field(dtype=ti.i32, shape=NUM_PARTICLES)

# 弹簧连接
spring_indices = ti.Vector.field(2, dtype=ti.i32, shape=NUM_SPRINGS)
spring_rest_lengths = ti.field(dtype=ti.f32, shape=NUM_SPRINGS)

# 渲染索引
indices = ti.field(dtype=ti.i32, shape=2 * (GRID_SIZE - 1) * (GRID_SIZE - 1) * 3)

# 当前积分方法
current_method = ti.field(dtype=ti.i32, shape=())

@ti.kernel
def init_positions():
    for i, j in ti.ndrange(GRID_SIZE, GRID_SIZE):
        idx = i * GRID_SIZE + j
        positions[idx] = ti.Vector([
            (i - GRID_SIZE / 2) * REST_LENGTH,
            0.5 + (j - GRID_SIZE / 2) * REST_LENGTH * 0.5,
            0.0
        ])
        velocities[idx] = ti.Vector([0.0, 0.0, 0.0])
        forces[idx] = ti.Vector([0.0, 0.0, 0.0])
        # 固定顶部两行质点
        if j >= GRID_SIZE - 2:
            fixed[idx] = 1
        else:
            fixed[idx] = 0

@ti.kernel
def init_springs():
    spring_idx = 0
    
    # 水平弹簧 (结构弹簧)
    for i, j in ti.ndrange(GRID_SIZE - 1, GRID_SIZE):
        idx1 = i * GRID_SIZE + j
        idx2 = (i + 1) * GRID_SIZE + j
        spring_indices[spring_idx] = ti.Vector([idx1, idx2])
        spring_rest_lengths[spring_idx] = REST_LENGTH
        spring_idx += 1
    
    # 垂直弹簧 (结构弹簧)
    for i, j in ti.ndrange(GRID_SIZE, GRID_SIZE - 1):
        idx1 = i * GRID_SIZE + j
        idx2 = i * GRID_SIZE + (j + 1)
        spring_indices[spring_idx] = ti.Vector([idx1, idx2])
        spring_rest_lengths[spring_idx] = REST_LENGTH
        spring_idx += 1
    
    # 对角线弹簧 (剪切弹簧)
    for i, j in ti.ndrange(GRID_SIZE - 1, GRID_SIZE - 1):
        idx1 = i * GRID_SIZE + j
        idx2 = (i + 1) * GRID_SIZE + (j + 1)
        spring_indices[spring_idx] = ti.Vector([idx1, idx2])
        spring_rest_lengths[spring_idx] = REST_LENGTH * ti.sqrt(2)
        spring_idx += 1
        
        idx1 = (i + 1) * GRID_SIZE + j
        idx2 = i * GRID_SIZE + (j + 1)
        spring_indices[spring_idx] = ti.Vector([idx1, idx2])
        spring_rest_lengths[spring_idx] = REST_LENGTH * ti.sqrt(2)
        spring_idx += 1

@ti.kernel
def init_indices():
    for i, j in ti.ndrange(GRID_SIZE - 1, GRID_SIZE - 1):
        idx = (i * (GRID_SIZE - 1) + j) * 6
        v0 = i * GRID_SIZE + j
        v1 = (i + 1) * GRID_SIZE + j
        v2 = i * GRID_SIZE + (j + 1)
        v3 = (i + 1) * GRID_SIZE + (j + 1)
        
        indices[idx] = v0
        indices[idx + 1] = v1
        indices[idx + 2] = v2
        
        indices[idx + 3] = v1
        indices[idx + 4] = v3
        indices[idx + 5] = v2

@ti.func
def compute_forces_on(idx):
    f = ti.Vector([0.0, MASS * GRAVITY, 0.0])
    
    f += -DAMPING * velocities[idx]
    
    for s in range(NUM_SPRINGS):
        a, b = spring_indices[s]
        if a == idx:
            diff = positions[a] - positions[b]
            dist = diff.norm()
            if dist > 1e-6:
                spring_force = -STIFFNESS * (dist - spring_rest_lengths[s]) * (diff / dist)
                ti.atomic_add(forces[idx], spring_force)
        elif b == idx:
            diff = positions[b] - positions[a]
            dist = diff.norm()
            if dist > 1e-6:
                spring_force = -STIFFNESS * (dist - spring_rest_lengths[s]) * (diff / dist)
                ti.atomic_add(forces[idx], spring_force)
    
    return f

@ti.func
def clamp_velocity(idx):
    v = velocities[idx]
    speed = v.norm()
    if speed > MAX_VELOCITY:
        velocities[idx] = v * (MAX_VELOCITY / speed)

@ti.kernel
def step_explicit():
    for i in range(NUM_PARTICLES):
        if fixed[i]:
            continue
        
        forces[i] = compute_forces_on(i)
        a = forces[i] / MASS
        
        velocities[i] += a * DT
        clamp_velocity(i)
        positions[i] += velocities[i] * DT

@ti.kernel
def step_semi_implicit():
    for i in range(NUM_PARTICLES):
        if fixed[i]:
            continue
        
        forces[i] = compute_forces_on(i)
        a = forces[i] / MASS
        
        velocities[i] += a * DT
        clamp_velocity(i)
    
    for i in range(NUM_PARTICLES):
        if fixed[i]:
            continue
        positions[i] += velocities[i] * DT

@ti.kernel
def step_implicit_iter():
    for i in range(NUM_PARTICLES):
        if fixed[i]:
            continue
        
        forces[i] = compute_forces_on(i)
        a = forces[i] / MASS
        velocities[i] += a * DT
        clamp_velocity(i)
    
    for iter in range(IMPLICIT_ITERATIONS):
        for i in range(NUM_PARTICLES):
            if fixed[i]:
                continue
            
            old_pos = positions[i]
            old_vel = velocities[i]
            
            positions[i] = old_pos + velocities[i] * DT
            
            forces[i] = compute_forces_on(i)
            a = forces[i] / MASS
            
            velocities[i] = old_vel + a * DT
            clamp_velocity(i)

def main():
    init_positions()
    init_springs()
    init_indices()
    
    window = ti.ui.Window("质点弹簧模型", (1024, 768), vsync=True)
    canvas = window.get_canvas()
    camera = ti.ui.Camera()
    
    camera.position(0.5, 0.3, 1.0)
    camera.lookat(0.0, 0.0, 0.0)
    
    paused = False
    current_method[None] = 0  # 0: explicit, 1: semi-implicit, 2: implicit
    
    while window.running:
        scene = window.get_scene()
        camera.track_user_inputs(window, movement_speed=0.01, hold_key=ti.ui.RMB)
        scene.set_camera(camera)
        
        scene.point_light((0.5, 1.0, 1.0), (1, 1, 1))
        scene.ambient_light((0.5, 0.5, 0.5))
        
        if not paused:
            if current_method[None] == 0:
                step_explicit()
            elif current_method[None] == 1:
                step_semi_implicit()
            elif current_method[None] == 2:
                step_implicit_iter()
        
        scene.mesh(positions, indices=indices, color=(0.8, 0.6, 0.4), show_wireframe=True)
        
        canvas.scene(scene)
        
        # GUI 控制面板
        window.GUI.begin("控制面板", 0.05, 0.05, 0.25, 0.3)
        
        if window.GUI.button("显式欧拉"):
            current_method[None] = 0
        
        if window.GUI.button("半隐式欧拉"):
            current_method[None] = 1
        
        if window.GUI.button("隐式欧拉"):
            current_method[None] = 2
        
        paused = window.GUI.checkbox("暂停", paused)
        
        if window.GUI.button("重置"):
            init_positions()
            for i in range(NUM_PARTICLES):
                velocities[i] = ti.Vector([0.0, 0.0, 0.0])
        
        window.GUI.text(f"当前方法: {['显式欧拉', '半隐式欧拉', '隐式欧拉'][current_method[None]]}")
        window.GUI.text(f"阻尼系数: {DAMPING}")
        window.GUI.text(f"劲度系数: {STIFFNESS}")
        
        window.GUI.end()
        
        window.show()

if __name__ == "__main__":
    main()
