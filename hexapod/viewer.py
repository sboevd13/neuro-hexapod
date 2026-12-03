"""Desktop operator console with two live views and hot-pluggable command sources."""

import time
import mujoco
import pygame as pg
from .controller import make_controller
from .inputs import Keyboard, Gamepad
from .ports import DT, tick
from .simulation import Simulation
from .world import CAMERA, COURSES, TITLES, Passage

STATUS = {
    "normal": "Обычная походка",
    "low": "Опускаю корпус",
    "narrow": "Сужаю постановку ног",
    "combined": "Сужаю шаг и опускаю корпус",
    "rough": "Выбираю опору на неровностях",
    "blocked": "Проход закрыт",
    "sensor_stop": "Нет измерения",
}
BG = (21, 28, 34)
TEXT = (232, 238, 235)
MUTED = (170, 187, 188)
ACCENT = (122, 216, 186)


class View:
    def __init__(self, sim):
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.model, 420, 640)
        self.small = mujoco.Renderer(sim.model, 144, 224)
        self.shell = (
            {sim.model.geom(n).id for n in sim.course.obstacles}
            if sim.course.passage
            else set()
        )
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
        # Only the external view is translucent. Physics and the onboard image stay intact.
        if self.shell and not onboard:
            for geom in renderer.scene.geoms:
                if (
                    geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
                    and geom.objid in self.shell
                ):
                    geom.rgba[3] = 0.28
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
        adaptive=None,
        replay=None,
        *,
        controller="neural",
        passage=None,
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
        self.seed, self.camera = seed, camera
        self.controller = (
            controller if adaptive is None else ("adaptive" if adaptive else "baseline")
        )
        self.passage = passage or Passage()
        self.editor = None
        self.onboard = False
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
        dimensions = self.passage if track == "passage" else None
        self.sim = Simulation(
            track, self.seed, "depth" if dimensions else self.camera, passage=dimensions
        )
        self.view = View(self.sim)
        self.ctrl = make_controller(self.controller)
        self.keyboard.held.clear()
        self.paused = False
        self.mode = "normal"

    def edit_passage(self, event):
        if event.type != pg.KEYDOWN:
            return
        key = event.key
        if key == pg.K_ESCAPE:
            self.editor = None
        elif key in (pg.K_TAB, pg.K_UP, pg.K_DOWN):
            self.field = 1 - self.field
            self.replace = True
        elif key in (pg.K_RETURN, pg.K_KP_ENTER):
            try:
                self.passage = Passage(*(float(v) for v in self.editor))
            except ValueError:
                self.invalid = True
                return
            self.editor = None
            self.reset("passage")
        elif key == pg.K_BACKSPACE:
            self.editor[self.field] = (
                "" if self.replace else self.editor[self.field][:-1]
            )
            self.replace = False
        else:
            char = getattr(event, "unicode", "").replace(",", ".")
            if len(char) == 1 and char in "0123456789.":
                value = "" if self.replace else self.editor[self.field]
                if len(value) < 8 and (char != "." or "." not in value):
                    self.editor[self.field] = value + char
                    self.replace = False
                    self.invalid = False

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
        elif self.editor is not None:
            self.edit_passage(event)
        elif event.type == pg.KEYDOWN and event.key == pg.K_F2:
            self.keyboard.held.clear()
            self.editor = [f"{self.passage.width_cm:g}", f"{self.passage.height_cm:g}"]
            self.field, self.replace, self.invalid = 0, True, False
        elif event.type in (pg.KEYDOWN, pg.KEYUP):
            down = event.type == pg.KEYDOWN
            key = pg.key.name(event.key)
            if down and not getattr(event, "repeat", False):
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
        if not self.paused and self.editor is None:
            self.mode = tick(self.source, self.sim, self.ctrl, self.sim).mode

    def label(self, text, pos, font=None, color=TEXT):
        self.canvas.blit((font or self.font).render(text, True, color), pos)

    def picture(self, array, rect):
        surface = pg.image.frombuffer(
            array.tobytes(), (array.shape[1], array.shape[0]), "RGB"
        )
        self.canvas.blit(pg.transform.smoothscale(surface, rect.size), rect)

    def draw(self):
        self.canvas.fill(BG)
        title = TITLES[COURSES.index(self.track)]
        if self.track == "passage":
            title += f"   {self.passage.width_cm:g} × {self.passage.height_cm:g} см"
        self.label(title, (20, 10), self.title_font)
        label = (
            "Нейросеть · 18 суставов"
            if self.controller == "neural"
            else self.controller
        )
        self.label(
            label + "  /  " + self.sim.camera_mode, (704, 16), self.small_font, ACCENT
        )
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
        if self.track == "passage" and self.mode not in ("blocked", "sensor_stop"):
            self.label(
                f"Высота центра корпуса   {self.sim.data.qpos[2]*100:.1f} см",
                (704, 346),
                self.small_font,
                MUTED,
            )
            self.label(
                f"Размах стоп   {self.sim.foot_span*100:.1f} см",
                (704, 369),
                self.small_font,
                MUTED,
            )
        self.label("W / S   вперёд / назад", (704, 407), self.small_font)
        self.label("A / D   влево / вправо", (704, 435), self.small_font)
        self.label("Q / E   поворот", (704, 463), self.small_font)
        self.label(
            "1–7  трасса     F2  размеры прохода     Tab  камера     R  сначала     Space  пауза     Esc  выход",
            (20, 551),
            self.small_font,
            MUTED,
        )
        self.label(f"{self.sim.time:.1f} с", (880, 549), self.small_font, MUTED)
        if self.editor is not None:
            shade = pg.Surface(self.canvas.get_size(), pg.SRCALPHA)
            shade.fill((0, 0, 0, 155))
            self.canvas.blit(shade, (0, 0))
            pg.draw.rect(self.canvas, BG, (226, 133, 548, 334), border_radius=14)
            self.label("Размеры прохода", (258, 158), self.title_font)
            self.label(
                "Трасса 7   /   Камера глубины   /   Размеры в см",
                (258, 201),
                self.small_font,
                MUTED,
            )
            for i, caption in enumerate(("Между стенами", "От пола до потолка")):
                y = 245 + i * 56
                self.label(caption, (258, y + 6))
                color = ACCENT if i == self.field else MUTED
                pg.draw.rect(self.canvas, color, (551, y, 185, 39), 2, border_radius=6)
                self.label(
                    self.editor[i] + (" ▏" if i == self.field else ""),
                    (563, y + 6),
                    color=color,
                )
            if self.invalid:
                self.label(
                    "Введите два числа от 1 до 500 см",
                    (258, 352),
                    self.small_font,
                    (251, 180, 111),
                )
            self.label(
                "Tab  сменить поле     Enter  начать заново     Esc  отмена",
                (258, 410),
                self.small_font,
            )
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
