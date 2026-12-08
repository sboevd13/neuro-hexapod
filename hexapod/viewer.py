"""Desktop operator console with two live views and hot-pluggable command sources."""

import time
import mujoco
import pygame as pg
from .controller import Controller
from .inputs import Keyboard, Gamepad
from .ports import DT, tick
from .simulation import Simulation
from .world import CAMERA, COURSES, TITLES

STATUS = {
    "normal": "Обычная походка",
    "low": "Опускаю корпус",
    "narrow": "Сужаю постановку ног",
    "rough": "Выбираю опору на неровностях",
    "blocked": "Проход закрыт",
    "sensor_stop": "Нет измерения",
}
BG = (21, 28, 34)
TEXT = (232, 238, 235)
MUTED = (170, 187, 188)
ACCENT = (122, 216, 186)
ABOUT_BUTTON = pg.Rect(806, 10, 174, 34)
ABOUT_PANEL = pg.Rect(124, 66, 752, 468)
CLOSE_BUTTON = pg.Rect(696, 472, 148, 38)

# SDL scancodes stay the same even if the layout changes before KEYUP.
PHYSICAL_KEYS = {
    pg.KSCAN_W: "w",
    pg.KSCAN_A: "a",
    pg.KSCAN_S: "s",
    pg.KSCAN_D: "d",
    pg.KSCAN_Q: "q",
    pg.KSCAN_E: "e",
    pg.KSCAN_R: "r",
}
CYRILLIC_KEYS = dict(zip("цфывйук", "wasdqer"))


def control_key(event):
    key = PHYSICAL_KEYS.get(getattr(event, "scancode", None))
    if key is not None:
        return key
    # Some backends and synthetic events supply only a logical keycode.
    if 0 < event.key <= 0x10FFFF:
        letter = chr(event.key).lower()
        if letter in CYRILLIC_KEYS:
            return CYRILLIC_KEYS[letter]
    return pg.key.name(event.key)


class View:
    def __init__(self, sim):
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.model, 420, 640)
        self.small = mujoco.Renderer(sim.model, 144, 224)
        self.chase = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.chase)
        self.chase.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.chase.azimuth = 58.0
        self.chase.elevation = -23.0
        self.chase.distance = 1.08

    def frame(self, onboard=False, small=False):
        self.chase.lookat[:] = self.sim.data.qpos[:3] + [0.08, 0, 0.015]
        renderer = self.small if small else self.renderer
        renderer.update_scene(self.sim.data, camera=CAMERA if onboard else self.chase)
        return renderer.render()

    def close(self):
        self.small.close()
        self.renderer.close()


class Console:
    def __init__(
        self,
        track,
        seed,
        input_name="keyboard",
        camera="depth",
        adaptive=True,
        replay=None,
    ):
        pg.display.init()
        pg.font.init()
        self.screen = pg.display.set_mode((1000, 600), pg.RESIZABLE)
        pg.display.set_caption("Гексапод · MuJoCo")
        self.canvas = pg.Surface((1000, 600))
        self.font = pg.font.SysFont("dejavusans,arial", 19)
        self.small_font = pg.font.SysFont("dejavusans,arial", 15)
        self.title_font = pg.font.SysFont("dejavusans,arial", 27, bold=True)
        self.keyboard = Keyboard()
        self.source = self.keyboard
        self.input_name = input_name
        self.gamepad = None
        if input_name == "gamepad":
            pg.joystick.init()
            if pg.joystick.get_count() < 1:
                pg.quit()
                raise ValueError(
                    "Геймпад не подключён. Доступен запуск с --input keyboard."
                )
            self.attach_pad(0)
        if replay is not None:
            self.source = replay
        self.seed, self.camera, self.adaptive = seed, camera, adaptive
        self.onboard = False
        self.about_open = False
        self.running = True
        self.view = self.sim = None
        self.reset(track)

    def attach_pad(self, index):
        self.gamepad = pg.joystick.Joystick(index)
        self.gamepad.init()
        self.source = Gamepad(self.gamepad)

    def reset(self, track):
        if self.view:
            self.view.close()
        if self.sim:
            self.sim.close()
        self.track = track
        self.sim = Simulation(track, self.seed, self.camera)
        self.view = View(self.sim)
        self.ctrl = Controller(self.adaptive)
        self.keyboard.held.clear()
        self.paused = False
        self.mode = "normal"

    def canvas_point(self, pos):
        # Mouse events use window pixels, while the UI is drawn at 1000 x 600.
        return tuple(
            p * size // max(1, window)
            for p, size, window in zip(pos, self.canvas.get_size(), self.screen.get_size())
        )

    def toggle_about(self):
        self.keyboard.held.clear()
        self.about_open = not self.about_open

    def event(self, event):
        if event.type == pg.QUIT:
            self.running = False
        elif event.type == pg.WINDOWFOCUSLOST:
            self.keyboard.held.clear()
        elif self.input_name == "gamepad" and event.type == pg.JOYDEVICEREMOVED:
            if self.gamepad and self.gamepad.get_instance_id() == event.instance_id:
                self.gamepad = None
                self.keyboard.held.clear()
                self.source = self.keyboard
        elif (
            self.input_name == "gamepad"
            and event.type == pg.JOYDEVICEADDED
            and self.gamepad is None
        ):
            self.attach_pad(event.device_index)
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            point = self.canvas_point(event.pos)
            if self.about_open:
                if CLOSE_BUTTON.collidepoint(point) or not ABOUT_PANEL.collidepoint(
                    point
                ):
                    self.toggle_about()
            elif ABOUT_BUTTON.collidepoint(point):
                self.toggle_about()
        elif event.type in (pg.KEYDOWN, pg.KEYUP):
            down = event.type == pg.KEYDOWN
            pressed = down and not getattr(event, "repeat", False)
            if pressed and (
                event.key == pg.K_F1 or (self.about_open and event.key == pg.K_ESCAPE)
            ):
                self.toggle_about()
                return
            if self.about_open:
                return
            key = control_key(event)
            if pressed:
                if key == "escape":
                    self.running = False
                elif key == "tab":
                    self.onboard = not self.onboard
                elif key == "r":
                    self.reset(self.track)
                elif key in tuple(str(i + 1) for i in range(len(COURSES))):
                    self.reset(COURSES[int(key) - 1])
                elif key == "space":
                    self.paused = not self.paused
                    self.keyboard.held.clear()
            if self.source is self.keyboard:
                self.keyboard.key(key, down)

    def step(self):
        if not self.paused and not self.about_open:
            self.mode = tick(self.source, self.sim, self.ctrl, self.sim).mode

    def label(self, text, pos, font=None, color=TEXT):
        self.canvas.blit((font or self.font).render(text, True, color), pos)

    def picture(self, array, rect):
        surface = pg.image.frombuffer(
            array.tobytes(), (array.shape[1], array.shape[0]), "RGB"
        )
        self.canvas.blit(pg.transform.smoothscale(surface, rect.size), rect)

    def button(self, rect, caption, shortcut, primary=False):
        hovered = rect.collidepoint(self.canvas_point(pg.mouse.get_pos()))
        fill = ACCENT if primary else (38, 63, 63)
        if hovered:
            fill = (155, 232, 205) if primary else (47, 82, 79)
        pg.draw.rect(self.canvas, fill, rect, border_radius=7)
        color = BG if primary else TEXT
        self.label(caption, (rect.x + 13, rect.centery - 9), self.small_font, color)
        width = self.small_font.size(shortcut)[0]
        self.label(
            shortcut,
            (rect.right - width - 13, rect.centery - 9),
            self.small_font,
            BG if primary else ACCENT,
        )

    def draw_about(self):
        shade = pg.Surface(self.canvas.get_size(), pg.SRCALPHA)
        shade.fill((2, 8, 12, 185))
        self.canvas.blit(shade, (0, 0))
        pg.draw.rect(self.canvas, BG, ABOUT_PANEL, border_radius=16)
        line = (57, 75, 82)
        pg.draw.rect(self.canvas, line, ABOUT_PANEL, width=1, border_radius=16)
        for y in (237, 450):
            pg.draw.line(self.canvas, line, (156, y), (844, y))

        self.label("О ПРОГРАММЕ", (156, 92), self.small_font, ACCENT)
        self.label("Симулятор гексапода", (154, 119), self.title_font)
        self.label("Симуляция на паузе", (690, 92), self.small_font, MUTED)
        description = (
            "Оператор задаёт направление движения шестиногого робота.",
            "Нейросеть, обученная методом PPO, корректирует базовую походку.",
            "По данным камеры контроллер меняет высоту корпуса и положение ног."
            if self.adaptive
            else "В базовом режиме адаптация к препятствиям отключена.",
        )
        for i, sentence in enumerate(description):
            self.label(sentence, (156, 165 + i * 21), self.small_font)

        self.label("Симуляция", (156, 257), self.font, ACCENT)
        self.label("Управление", (521, 257), self.font, ACCENT)
        details = (
            ("Физика", f"MuJoCo {mujoco.__version__}"),
            ("Модель", "6 ног, 18 суставов"),
            ("Частота команд", f"{round(1 / DT)} Гц"),
            ("Данные камеры", "Карта глубины" if self.camera == "depth" else "RGB"),
            ("Режим", "Адаптивный" if self.adaptive else "Базовый"),
        )
        controls = (
            ("WASD / стрелки", "Движение"),
            ("Q / E", "Поворот"),
            ("1–6", "Выбор трассы"),
            ("Tab", "Смена камеры"),
            ("Пробел / R", "Пауза / перезапуск"),
        )
        for x, gap, rows in ((156, 150, details), (521, 150, controls)):
            for i, (name, value) in enumerate(rows):
                y = 296 + 28 * i
                self.label(name, (x, y), self.small_font, MUTED)
                self.label(value, (x + gap, y), self.small_font)
        self.label("Разработка проекта · sboevd13", (156, 470), self.small_font)
        self.label(
            "Исходный проект · Roman Aristov, MIT", (156, 493), self.small_font, MUTED
        )
        self.button(CLOSE_BUTTON, "Закрыть", "Esc", primary=True)

    def draw(self):
        self.canvas.fill(BG)
        self.label(TITLES[COURSES.index(self.track)], (20, 10), self.title_font)
        self.button(ABOUT_BUTTON, "О программе", "F1")
        self.label(
            "С камеры" if self.onboard else "Вид со стороны",
            (22, 51),
            self.small_font,
            MUTED,
        )
        self.picture(self.view.frame(self.onboard), pg.Rect(20, 80, 665, 436))
        self.label(
            "Вид со стороны" if self.onboard else "Бортовая камера",
            (704, 51),
            self.small_font,
            MUTED,
        )
        self.picture(
            self.view.frame(not self.onboard, True), pg.Rect(704, 80, 276, 178)
        )
        self.label("Режим движения", (704, 284), self.small_font, MUTED)
        notice = "Пауза" if self.paused else STATUS[self.mode]
        self.label(
            notice,
            (704, 313),
            self.small_font if len(notice) > 24 else self.font,
            (251, 180, 111) if self.mode in ("blocked", "sensor_stop") else ACCENT,
        )
        if self.mode in ("blocked", "sensor_stop"):
            self.label("S — отступить", (704, 344), self.small_font)
        self.label("W / S   вперёд / назад", (704, 397), self.small_font)
        self.label("A / D   влево / вправо", (704, 425), self.small_font)
        self.label("Q / E   поворот", (704, 453), self.small_font)
        self.label(
            "1–6   трасса      Tab   камера      R   сначала      Space   пауза      Esc   выход",
            (20, 551),
            self.small_font,
            MUTED,
        )
        self.label(f"{self.sim.time:.1f} с", (880, 549), self.small_font, MUTED)
        if self.about_open:
            self.draw_about()
        self.screen.blit(
            pg.transform.smoothscale(self.canvas, self.screen.get_size()), (0, 0)
        )
        pg.display.flip()

    def loop(self):
        last = time.monotonic()
        balance = 0.0
        clock = pg.time.Clock()
        try:
            while self.running:
                for event in pg.event.get():
                    self.event(event)
                now = time.monotonic()
                balance += min(0.15, now - last)
                last = now
                while balance >= DT:
                    self.step()
                    balance -= DT
                self.draw()
                clock.tick(30)
        finally:
            self.close()

    def close(self):
        if self.view:
            self.view.close()
            self.view = None
        if self.sim:
            self.sim.close()
            self.sim = None
        pg.quit()
