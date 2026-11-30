"""Window, main loop, scenes (title / play / game over / clear) and the HUD."""
from __future__ import annotations

import pygame

from .assets import Assets
from .content import Content, ContentError
from .controllers import PlayerController
from . import placeholder_art
from .pixelfont import PixelFont
from .settings import CONTENT, FPS, HEIGHT, WIDTH, u
from .world import World

HELP = "F1 BOXES  F5 RELOAD  F11 FULLSCREEN  P PAUSE  ESC BACK"


class Game:
    def __init__(self):
        pygame.mixer.pre_init(22050, -16, 1, 256)
        pygame.init()
        try:
            pygame.mixer.init()
        except pygame.error:
            print("[audio] no audio device, running silent")
        pygame.joystick.init()
        # The game draws on a WIDTH x HEIGHT canvas that is shown at a WHOLE-number
        # scale (2x, 3x...), black bars around it. A stretched scale (e.g. 3.56x on a
        # 1366x768 screen) makes some art pixels 3 wide and some 4: it looks blurry.
        # Start fullscreen when that shows the game bigger than a window can
        # (e.g. a 1366x768 screen: a window only fits 1x, fullscreen fits 2x).
        dw, dh = pygame.display.get_desktop_sizes()[0]
        self.fullscreen = min(dw // WIDTH, dh // HEIGHT) > self._window_scale()
        self._open_window()
        self.screen = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 16)
        self.big = pygame.font.Font(None, 44)
        self.assets = Assets()
        self.content = None
        self.error = None
        self.world = None
        self.scene = "title"
        self.debug = False
        self.paused = False
        self.running = True
        self.reload()

    # ------------------------------------------------------------------ content
    def reload(self):
        try:
            content = Content.load()
        except ContentError as e:
            self.error = str(e)
            print("[content]", e)
            return
        self.content, self.error = content, None
        self.assets.clear()
        self.load_fonts()
        pygame.display.set_caption(content.game.title)
        self.controller = PlayerController(content.game.controls, content.game.gamepad)
        if self.scene == "play" and self.world:
            self.start_stage(self.stage_index, self.world.lives, self.world.score)

    def load_fonts(self):
        ui = self.content.game.ui
        path = CONTENT / ui.font if ui.font else None
        if path and not path.exists():
            print(f"[ui] font '{ui.font}' not found in content/, using default")
            path = None
        if path:  # a .ttf from content/ui
            self.font = pygame.font.Font(str(path), ui.font_size or max(10, round(u(18))))
            self.big = pygame.font.Font(str(path), ui.title_size or round(u(48)))
        else:     # the built-in 5x7 pixel font, crisp at native resolution
            self.font = PixelFont(max(1, round(u(1.7))))
            self.big = PixelFont(max(2, round(u(5))))

    def start_stage(self, index, lives, score):
        self.stage_index = index
        sid = self.content.game.stages[index]
        self.world = World(self.content, self.assets, sid, self.controller, lives, score)
        self.scene = "play"

    def new_game(self):
        self.start_stage(0, self.content.game.lives - 1, 0)

    # ------------------------------------------------------------------ loop
    def run(self):
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000.0, 1 / 20)
            for e in pygame.event.get():
                self.handle_event(e)
            if self.scene == "play" and not self.paused and not self.error:
                self.world.update(dt)
                if self.world.status == "gameover":
                    self.scene = "gameover"
                elif self.world.status == "clear":
                    if self.stage_index + 1 < len(self.content.game.stages):
                        self.start_stage(self.stage_index + 1, self.world.lives, self.world.score)
                    else:
                        self.scene = "clear"
            self.draw()
            self.present()
        pygame.quit()

    def _open_window(self):
        if self.fullscreen:
            self.window = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            return
        k = self._window_scale()
        self.window = pygame.display.set_mode((WIDTH * k, HEIGHT * k), pygame.RESIZABLE)

    @staticmethod
    def _window_scale():
        dw, dh = pygame.display.get_desktop_sizes()[0]
        return max(1, min((dw - 16) // WIDTH, (dh - 80) // HEIGHT))  # room for title bar + taskbar

    def present(self):
        ww, wh = self.window.get_size()
        k = max(1, min(ww // WIDTH, wh // HEIGHT))
        img = self.screen if k == 1 else pygame.transform.scale(self.screen, (WIDTH * k, HEIGHT * k))
        self.window.fill((0, 0, 0))
        self.window.blit(img, ((ww - WIDTH * k) // 2, (wh - HEIGHT * k) // 2))
        pygame.display.flip()

    def handle_event(self, e):
        if e.type == pygame.QUIT:
            self.running = False
            return
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_F5:
                self.reload()
            elif e.key == pygame.K_F1:
                self.debug = not self.debug
            elif e.key == pygame.K_F11:
                self.fullscreen = not self.fullscreen
                self._open_window()
            elif e.key == pygame.K_ESCAPE:
                if self.scene == "title":
                    self.running = False
                else:
                    self.scene, self.paused = "title", False
            elif e.key == pygame.K_p and self.scene == "play":
                self.paused = not self.paused
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.scene != "play" and self.content and not self.error:
                self.new_game()
        if self.content:
            self.controller.handle_event(e)
            if (e.type == pygame.JOYBUTTONDOWN and e.button == 7 and self.scene != "play"
                    and not self.error):
                self.new_game()

    # ------------------------------------------------------------------ draw
    def text(self, s, pos, font=None, color=(255, 255, 255), center=False):
        font = font or self.font
        img = font.render(s, False, color)
        shadow = font.render(s, False, (0, 0, 0))
        r = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(shadow, r.move(1, 1))  # 1 art pixel drop shadow
        self.screen.blit(img, r)

    def draw(self):
        s = self.screen
        s.fill((16, 12, 24))
        if self.content is None:
            self.draw_error()
            return
        if self.scene == "title":
            cx, cy = WIDTH // 2, HEIGHT // 2
            self.text(self.content.game.title, (cx, cy - u(80)), self.big, (255, 210, 80), center=True)
            if int(pygame.time.get_ticks() / 500) % 2:
                self.text("PRESS ENTER", (cx, cy - u(10)), center=True)
            self.text("MOVE: ARROWS/WASD  ATTACK: J/Z  JUMP: K/X/SPACE", (cx, cy + u(50)), center=True, color=(190, 190, 210))
            self.text("JUMP+ATTACK = KICK   ATTACK TWICE = FINISHER", (cx, cy + u(70)), center=True, color=(190, 190, 210))
            self.text(HELP, (cx, HEIGHT - u(24)), center=True, color=(120, 120, 150))
        else:
            self.world.draw(s, self.debug)
            self.draw_hud()
            cx, cy = WIDTH // 2, HEIGHT // 2
            if self.scene == "gameover":
                self.text("GAME OVER", (cx, cy - u(30)), self.big, (255, 80, 80), center=True)
                self.text("Enter to retry", (cx, cy + u(20)), center=True)
            elif self.scene == "clear":
                self.text("STAGE CLEAR!", (cx, cy - u(30)), self.big, (120, 255, 140), center=True)
                self.text(f"Score {self.world.score}   -   Enter to play again", (cx, cy + u(20)), center=True)
            elif self.paused:
                self.text("PAUSED", (cx, cy - u(20)), self.big, center=True)
        if self.error:
            self.draw_error()

    # ------------------------------------------------------------------ HUD
    # The HUD is built from replaceable images in content/ui/ (see game.json "ui"):
    #   portrait_frame.png - frame drawn over the fighter's portrait (transparent window inside)
    #   bar_frame.png      - frame drawn over the health fill; "bar_inset" says where the fill goes
    #   go.png             - the blinking "GO ->" sign
    def ui_image(self, name):
        ui = self.content.game.ui
        makers = {"portrait_frame": placeholder_art.ui_portrait_frame, "bar_frame": placeholder_art.ui_bar_frame,
                  "go_sign": placeholder_art.ui_go_sign}
        return self.assets.content_image(getattr(ui, name), makers[name])

    def health_bar(self, x, y, frac, color, flip=False):
        frame = self.ui_image("bar_frame")
        l, t, r, b = self.content.game.ui.bar_inset
        fw, fh = frame.get_size()
        iw, ih = fw - l - r, fh - t - b
        fill = round(iw * max(0.0, min(1.0, frac)))
        self.screen.fill((50, 14, 22), (x + l, y + t, iw, ih))
        fx = x + l + (iw - fill if flip else 0)
        self.screen.fill(color, (fx, y + t, fill, ih))
        light = tuple(min(255, c + 70) for c in color)
        self.screen.fill(light, (fx, y + t, fill, max(1, ih // 4)))
        self.screen.blit(frame, (x, y))
        return fw, fh

    def portrait(self, sprites, x, y):
        frame = self.ui_image("portrait_frame")
        fw, fh = frame.get_size()
        k = max(2, round(u(4)))  # frame border width
        inner = (fw - 2 * k, fh - 2 * k)
        self.screen.fill((30, 30, 40), (x + k, y + k, *inner))  # backing for transparent portraits
        if sprites.portrait:
            img = sprites.portrait if sprites.portrait.get_size() == inner else pygame.transform.scale(sprites.portrait, inner)
            self.screen.blit(img, (x + k, y + k))
        self.screen.blit(frame, (x, y))
        return fw, fh

    def draw_hud(self):
        w = self.world
        p = w.player
        # player: portrait, name + lives, health bar, score
        m = round(u(8))                                   # screen margin
        pw, ph = self.portrait(p.sprites, m, m)
        x = m + pw + round(u(6))
        self.text(f"{p.fdef.name.upper()}  x{w.lives}", (x, m + round(u(2))))
        frac = p.hp / p.max_hp
        bar_y = m + round(u(20))
        bw, bh = self.health_bar(x, bar_y, frac, (70, 210, 80) if frac > 0.3 else (230, 70, 50))
        self.text(f"{w.score:07d}", (x, bar_y + bh + round(u(4))), color=(255, 220, 120))
        # enemy you last hit: mirrored on the right
        t = w.target
        if t is not None and w.target_timer > 0:
            ex = WIDTH - m
            if t.sprites.portrait:
                epw, _ = self.portrait(t.sprites, ex - pw, m)
                ex -= epw + round(u(6))
            bw = self.ui_image("bar_frame").get_width()
            name = t.fdef.name.upper()
            self.text(name, (ex - self.font.size(name)[0], m + round(u(2))))
            self.health_bar(ex - bw, bar_y, t.hp / t.max_hp, (220, 50, 40), flip=True)
        if w.go_timer > 0 and not w.wave_live and int(w.time * 3) % 2 == 0:
            go = self.ui_image("go_sign")
            self.screen.blit(go, (WIDTH - go.get_width() - round(u(12)), HEIGHT // 2 - round(u(60))))
        if self.debug:
            self.text(f"fps {self.clock.get_fps():.0f}  x {p.x:.0f}  y {p.y:.0f}  state {p.state}  anim {p.anim.name}:{p.anim.frame}",
                      (round(u(6)), HEIGHT - round(u(16))), color=(200, 255, 200))
    def draw_error(self):
        box = pygame.Rect(round(u(10)), HEIGHT - round(u(70)), WIDTH - round(u(20)), round(u(60)))
        pygame.draw.rect(self.screen, (60, 0, 0), box)
        pygame.draw.rect(self.screen, (255, 80, 80), box, 1)
        self.text("CONTENT ERROR - fix the file and press F5:", (box.x + 4, box.y + 2), color=(255, 160, 160))
        lh = self.font.get_linesize()
        words, line, y = self.error.split(" "), "", box.y + 4 + lh
        for wd in words:
            if self.font.size(line + wd)[0] > box.w - 12:
                self.text(line, (box.x + 4, y))
                line, y = "", y + lh
            line += wd + " "
        self.text(line, (box.x + 4, y))
