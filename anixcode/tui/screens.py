"""Dialogs: permission, model setup, sessions, help."""
from __future__ import annotations
from ..i18n import tr

import asyncio
from datetime import datetime
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button, DirectoryTree, Input, Label, Markdown, OptionList, Select, Static, TabbedContent, TabPane,
)

from .. import projects, providers
from ..llm import LLMClient, LLMError, make_client
from ..settings import Credentials, Settings, mask, save_auth, save_settings
from ..tools.base import IGNORE_DIRS


class ProviderEditScreen(ModalScreen[dict | None]):
    """Add your own OpenAI-compatible provider."""

    BINDINGS = [("escape", "cancel", tr("Отмена"))]

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(tr("Свой провайдер"), classes="dialog-title")
            yield Label(tr("Подойдёт любой сервер с OpenAI-совместимым API: свой роутер, прокси, облако."),
                        classes="hint")
            yield Label(tr("Название"))
            yield Input(placeholder=tr("например: Мой ANIX"), id="p-name")
            yield Label(tr("Адрес API (обычно заканчивается на /v1)"))
            yield Input(placeholder="http://localhost:3001/v1", id="p-url")
            yield Label(tr("API-ключ (если нужен)"))
            yield Input(password=True, placeholder=tr("оставьте пустым, если ключ не нужен"), id="p-key")
            yield Static(id="p-status", classes="hint")
            with Horizontal(classes="buttons"):
                yield Button(tr("Добавить"), id="p-save", variant="primary")
                yield Button(tr("Проверить"), id="p-test")
                yield Button(tr("Отмена"), id="p-cancel")

    def on_mount(self) -> None:
        self.query_one("#p-name", Input).focus()

    def _values(self) -> tuple[str, str, str]:
        return (self.query_one("#p-name", Input).value.strip(), self.query_one("#p-url", Input).value.strip(),
                self.query_one("#p-key", Input).value.strip())

    @on(Button.Pressed, "#p-test")
    def _test_pressed(self) -> None:
        self.test_connection()

    @work(exclusive=True)
    async def test_connection(self) -> None:
        status = self.query_one("#p-status", Static)
        _name, url, key = self._values()
        if not url.startswith(("http://", "https://")):
            status.update(Text(tr("Адрес должен начинаться с http:// или https://"), style="red"))
            return
        status.update(tr("Проверяю…"))
        client = LLMClient(url, key, timeout=20)
        try:
            models = await client.list_models()
        except LLMError as e:
            status.update(Text(str(e), style="red"))
            return
        finally:
            await client.aclose()
        status.update(Text(tr('✓ Работает, моделей: {0}', len(models)) if models else
                           tr("✓ Сервер отвечает (список моделей пуст, название модели впишете вручную)"),
                           style="green"))

    @on(Button.Pressed, "#p-save")
    def _save(self) -> None:
        name, url, key = self._values()
        status = self.query_one("#p-status", Static)
        if not name:
            status.update(Text(tr("Введите название."), style="red"))
            return
        if not url.startswith(("http://", "https://")):
            status.update(Text(tr("Адрес должен начинаться с http:// или https://"), style="red"))
            return
        self.dismiss({"name": name, "base_url": url, "api_key": key})

    @on(Button.Pressed, "#p-cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)


class SetupScreen(ModalScreen[bool]):
    """Pick a provider, paste a key, choose a model."""

    BINDINGS = [("escape", "cancel", tr("Отмена"))]

    def __init__(self, settings: Settings, auth: dict[str, Credentials], base: Path | None = None) -> None:
        super().__init__()
        self.settings = settings
        self.auth = auth
        self.base = base
        self._model_ids: list[str] = []

    def _options(self) -> list[tuple[str, str]]:
        return [(("★ " if p.is_user else "") + p.name, p.id) for p in providers.all_providers(self.settings)]

    def compose(self) -> ComposeResult:
        ids = {p.id for p in providers.all_providers(self.settings)}
        current = self.settings.provider if self.settings.provider in ids else "deepseek"
        with Vertical(id="dialog"):
            yield Label(tr("Подключение модели"), classes="dialog-title")
            yield Label(tr("Провайдер"))
            with Horizontal(id="provider-row"):
                yield Select(self._options(), value=current, allow_blank=False, id="provider")
                yield Button(tr("＋ Свой"), id="add-provider")
                yield Button(tr("Удалить"), id="del-provider", variant="error")
            yield Label(tr("API-ключ"))
            yield Input(password=True, id="key")
            yield Static(id="key-hint", classes="hint")
            yield Label(tr("Адрес сервера"))
            yield Input(id="base-url")
            yield Label(tr("Модель"))
            with Horizontal(id="model-row"):
                yield Input(id="model", placeholder=tr("название модели"))
                yield Button(tr("Список моделей"), id="fetch")
            yield OptionList(id="models")
            yield Static(id="setup-error", classes="error")
            with Horizontal(classes="buttons"):
                yield Button(tr("Сохранить"), id="save", variant="primary")
                yield Button(tr("Отмена"), id="cancel")

    def on_mount(self) -> None:
        self._fill(self.provider_id)

    @property
    def provider_id(self) -> str:
        return str(self.query_one("#provider", Select).value)

    @on(Select.Changed, "#provider")
    def _provider_changed(self, event: Select.Changed) -> None:
        self._fill(str(event.value))

    def _fill(self, pid: str) -> None:
        p = providers.get(pid, self.settings)
        cred = self.auth.get(pid, Credentials())
        key = self.query_one("#key", Input)
        key.value = ""
        key.placeholder = tr('сохранён: {0}', mask(cred.api_key)) if cred.api_key else ("sk-…" if p.needs_key else tr("не обязателен"))
        hint = tr('Где взять ключ: {0}', p.key_url) if p.key_url else (tr("Ключ не нужен") if not p.needs_key else "")
        self.query_one("#key-hint", Static).update(hint)
        self.query_one("#base-url", Input).value = cred.base_url or p.base_url
        model = self.settings.model if self.settings.provider == pid else p.default_model
        self.query_one("#model", Input).value = model
        self.query_one("#models", OptionList).remove_class("visible")
        self.query_one("#setup-error", Static).update("")
        self.query_one("#del-provider", Button).display = p.is_user

    def _reload_options(self, select_id: str) -> None:
        select = self.query_one("#provider", Select)
        select.set_options(self._options())
        select.value = select_id
        self._fill(select_id)

    @on(Button.Pressed, "#add-provider")
    def _add_provider(self) -> None:
        def done(result: dict | None) -> None:
            if not result:
                return
            existing = {d["id"] for d in self.settings.custom_providers}
            pid = providers.make_id(result["name"], existing)
            self.settings.custom_providers.append({"id": pid, "name": result["name"], "base_url": result["base_url"]})
            if result["api_key"]:
                self.auth[pid] = Credentials(api_key=result["api_key"])
                save_auth(self.auth, self.base)
            save_settings(self.settings, self.base)
            self._reload_options(pid)
            self.notify(tr('Провайдер «{0}» добавлен. Выберите модель.', result['name']), timeout=3)

        self.app.push_screen(ProviderEditScreen(), done)

    @on(Button.Pressed, "#del-provider")
    def _delete_provider(self) -> None:
        pid = self.provider_id
        if not pid.startswith("user:"):
            return
        self.settings.custom_providers = [d for d in self.settings.custom_providers if d["id"] != pid]
        self.auth.pop(pid, None)
        if self.settings.provider == pid:
            self.settings.provider, self.settings.model = "", ""
        save_auth(self.auth, self.base)
        save_settings(self.settings, self.base)
        self._reload_options("deepseek")

    def _current_key(self) -> str:
        typed = self.query_one("#key", Input).value.strip()
        return typed or self.auth.get(self.provider_id, Credentials()).api_key

    @on(Button.Pressed, "#fetch")
    def _fetch_pressed(self) -> None:
        self.fetch_models()

    @work(exclusive=True)
    async def fetch_models(self) -> None:
        error = self.query_one("#setup-error", Static)
        error.update(tr("Загружаю список моделей…"))
        base_url = self.query_one("#base-url", Input).value.strip()
        client = make_client(base_url, self._current_key(), provider=self.provider_id)
        try:
            models = await client.list_models()
        except LLMError as e:
            error.update(str(e))
            return
        finally:
            await client.aclose()
        if not models:
            error.update(tr("Сервер не вернул список. Впишите название модели вручную."))
            return
        self._model_ids = models
        box = self.query_one("#models", OptionList)
        box.clear_options()
        box.add_options(models)
        box.add_class("visible")
        error.update(tr('Моделей: {0}. Выберите стрелками и Enter.', len(models)))
        box.focus()

    @on(OptionList.OptionSelected, "#models")
    def _model_picked(self, event: OptionList.OptionSelected) -> None:
        self.query_one("#model", Input).value = self._model_ids[event.option_index]
        self.query_one("#models", OptionList).remove_class("visible")

    @on(Button.Pressed, "#save")
    def _save(self) -> None:
        pid = self.provider_id
        p = providers.get(pid, self.settings)
        base_url = self.query_one("#base-url", Input).value.strip()
        model = self.query_one("#model", Input).value.strip()
        typed_key = self.query_one("#key", Input).value.strip()
        error = self.query_one("#setup-error", Static)
        if not base_url.startswith(("http://", "https://")):
            error.update(tr("Укажите адрес сервера, начиная с http:// или https://"))
            return
        if p.needs_key and not self._current_key():
            error.update(tr("Вставьте API-ключ."))
            return
        if not model:
            error.update(tr("Укажите модель или нажмите «Список моделей»."))
            return
        cred = self.auth.get(pid, Credentials())
        if typed_key:
            cred.api_key = typed_key
        if p.is_user:  # the address belongs to the provider entry itself
            for d in self.settings.custom_providers:
                if d["id"] == pid:
                    d["base_url"] = base_url
            cred.base_url = ""
        else:
            cred.base_url = "" if base_url == p.base_url else base_url
        self.auth[pid] = cred
        self.settings.provider, self.settings.model = pid, model
        save_auth(self.auth, self.base)
        save_settings(self.settings, self.base)
        self.dismiss(True)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.dismiss(False)


class ModelPickerScreen(ModalScreen[str | None]):
    """Quick model switcher for the active provider: live fetch + search filter.

    Returns:
      - chosen model id (str)
      - "__connect__" if the user wants to switch provider / edit API key
      - None on cancel
    """

    BINDINGS = [("escape", "cancel", tr("Отмена"))]

    def __init__(self, provider_name: str, current_model: str, client) -> None:
        super().__init__()
        self._provider_name = provider_name
        self._current_model = current_model
        self._client = client
        self._all_models: list[str] = []
        self._filtered: list[str] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(tr("Модель · {0}", self._provider_name), classes="dialog-title")
            yield Input(placeholder=tr("Поиск или название модели…"), id="model-filter")
            yield Static(tr("Загружаю список моделей…"), id="model-picker-status", classes="hint")
            yield OptionList(id="model-picker-list")
            with Horizontal(classes="buttons"):
                yield Button(tr("Выбрать"), id="mp-pick", variant="primary")
                yield Button(tr("Провайдер и ключ"), id="mp-connect")
                yield Button(tr("Отмена"), id="mp-cancel")

    def on_mount(self) -> None:
        self.query_one("#model-filter", Input).focus()
        self._load_models()

    @work(exclusive=True, group="model-picker")
    async def _load_models(self) -> None:
        status = self.query_one("#model-picker-status", Static)
        try:
            models = await self._client.list_models()
        except LLMError as e:
            status.update(Text(str(e).splitlines()[0], style="red"))
            return
        self._all_models = models
        if not models:
            status.update(tr("Сервер не вернул список — введите название модели и нажмите Enter."))
            return
        self._render_list(self.query_one("#model-filter", Input).value)

    def _render_list(self, query: str) -> None:
        q = query.strip().lower()
        self._filtered = [m for m in self._all_models if not q or q in m.lower()]
        box = self.query_one("#model-picker-list", OptionList)
        box.clear_options()
        for m in self._filtered:
            if m == self._current_model:
                box.add_option(Text.assemble(("● ", "bold"), (m, "bold")))
            else:
                box.add_option(Text(f"  {m}"))
        status = self.query_one("#model-picker-status", Static)
        status.update(tr("Моделей: {0} · ↑↓ и Enter для выбора", len(self._filtered)))
        if self._filtered:
            if self._current_model in self._filtered and not q:
                box.highlighted = self._filtered.index(self._current_model)
            else:
                box.highlighted = 0

    @on(Input.Changed, "#model-filter")
    def _filter_changed(self, event: Input.Changed) -> None:
        if self._all_models:
            self._render_list(event.value)

    @on(Input.Submitted, "#model-filter")
    def _filter_submitted(self) -> None:
        self._confirm()

    @on(OptionList.OptionSelected, "#model-picker-list")
    def _option_picked(self, event: OptionList.OptionSelected) -> None:
        if 0 <= event.option_index < len(self._filtered):
            self.dismiss(self._filtered[event.option_index])

    def _confirm(self) -> None:
        box = self.query_one("#model-picker-list", OptionList)
        typed = self.query_one("#model-filter", Input).value.strip()
        if self._filtered and box.highlighted is not None and 0 <= box.highlighted < len(self._filtered):
            self.dismiss(self._filtered[box.highlighted])
        elif typed:
            self.dismiss(typed)

    def on_key(self, event) -> None:
        if event.key in ("down", "up") and self._filtered:
            box = self.query_one("#model-picker-list", OptionList)
            if event.key == "down":
                box.action_cursor_down()
            else:
                box.action_cursor_up()
            event.stop()
            event.prevent_default()

    @on(Button.Pressed, "#mp-pick")
    def _pick_pressed(self) -> None:
        self._confirm()

    @on(Button.Pressed, "#mp-connect")
    def _connect_pressed(self) -> None:
        self.dismiss("__connect__")

    @on(Button.Pressed, "#mp-cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)


class ThemeScreen(ModalScreen[str | None]):
    """Theme picker with live preview."""

    BINDINGS = [("escape", "cancel", tr("Отмена"))]

    def __init__(self, themes: list[tuple[str, str]], current: str) -> None:
        super().__init__()
        self.themes = themes
        self.original = current

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(tr("Тема"), classes="dialog-title")
            yield OptionList(*[label for _name, label in self.themes], id="theme-list")
            yield Label(tr("↑↓ — посмотреть · Enter — выбрать · Esc — отмена"), classes="hint")

    def on_mount(self) -> None:
        box = self.query_one("#theme-list", OptionList)
        names = [n for n, _ in self.themes]
        if self.original in names:
            box.highlighted = names.index(self.original)
        box.focus()

    @on(OptionList.OptionHighlighted, "#theme-list")
    def _preview(self, event: OptionList.OptionHighlighted) -> None:
        import contextlib
        with contextlib.suppress(Exception):
            self.app.theme = self.themes[event.option_index][0]

    @on(OptionList.OptionSelected, "#theme-list")
    def _picked(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self.themes[event.option_index][0])

    def action_cancel(self) -> None:
        import contextlib
        with contextlib.suppress(Exception):
            self.app.theme = self.original
        self.dismiss(None)


class SessionsScreen(ModalScreen[str | None]):
    """Interactive chat switcher: live search, current chat indicator, create new, delete, all-projects toggle."""

    BINDINGS = [
        ("escape", "close", tr("Закрыть")),
        ("delete", "delete_selected", tr("Удалить")),
    ]

    def __init__(self, sessions: list, current_id: str = "", on_delete=None,
                 all_sessions: list | None = None) -> None:
        super().__init__()
        self._project_sessions = list(sessions)
        self._all_sessions = list(all_sessions) if all_sessions is not None else list(sessions)
        self._current_id = current_id
        self._on_delete = on_delete
        self._show_all = False
        self._filtered: list = []

    def _source_list(self) -> list:
        return self._all_sessions if self._show_all else self._project_sessions

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(tr("Чаты и сессии"), classes="dialog-title")
            yield Input(placeholder=tr("Поиск чата по названию или модели…"), id="session-filter")
            yield Static("", id="session-status", classes="hint")
            yield OptionList(id="session-list")
            with Horizontal(classes="buttons"):
                yield Button(tr("Открыть"), id="sess-open", variant="primary")
                yield Button(tr("＋ Новый чат"), id="sess-new")
                if self._on_delete is not None:
                    yield Button(tr("Удалить"), id="sess-del", variant="error")
                if len(self._all_sessions) > len(self._project_sessions):
                    yield Button(tr("Все проекты"), id="sess-scope")
                yield Button(tr("Закрыть"), id="sess-close")

    def on_mount(self) -> None:
        self._render_list("")
        self.query_one("#session-filter", Input).focus()

    def _row_label(self, s) -> Text:
        is_cur = s.id == self._current_id
        ts = datetime.fromtimestamp(s.updated).strftime("%d.%m %H:%M")
        cnt = getattr(s, "message_count", 0) or len(getattr(s, "messages", ()))
        title = s.title or tr("Новая сессия")
        out = Text()
        out.append("● " if is_cur else "  ", style="bold green" if is_cur else "dim")
        out.append(title[:46] + ("…" if len(title) > 46 else ""), style="bold" if is_cur else "")
        meta_parts = [ts]
        if cnt:
            meta_parts.append(tr("{0} сообщ.", cnt))
        if s.model:
            meta_parts.append(s.model)
        if self._show_all and s.cwd:
            meta_parts.append(Path(s.cwd).name or s.cwd)
        out.append("   " + " · ".join(meta_parts), style="dim")
        return out

    def _render_list(self, query: str) -> None:
        q = query.strip().lower()
        src = self._source_list()
        self._filtered = [
            s for s in src
            if not q or q in (s.title or "").lower() or q in (s.model or "").lower() or q in (s.cwd or "").lower()
        ]
        box = self.query_one("#session-list", OptionList)
        box.clear_options()
        for s in self._filtered:
            box.add_option(self._row_label(s))
        status = self.query_one("#session-status", Static)
        if not self._filtered:
            status.update(tr("Чатов не найдено. Нажмите «＋ Новый чат» или Esc."))
        else:
            status.update(tr("Чатов: {0} · ↑↓ выбрать · Enter открыть · Del удалить", len(self._filtered)))
            ids = [s.id for s in self._filtered]
            box.highlighted = ids.index(self._current_id) if (self._current_id in ids and not q) else 0

    def _selected_session(self):
        box = self.query_one("#session-list", OptionList)
        if self._filtered and box.highlighted is not None and 0 <= box.highlighted < len(self._filtered):
            return self._filtered[box.highlighted]
        return None

    @on(Input.Changed, "#session-filter")
    def _filter_changed(self, event: Input.Changed) -> None:
        self._render_list(event.value)

    @on(Input.Submitted, "#session-filter")
    def _filter_submitted(self) -> None:
        self._open_selected()

    @on(OptionList.OptionSelected, "#session-list")
    def _picked(self, event: OptionList.OptionSelected) -> None:
        if 0 <= event.option_index < len(self._filtered):
            self.dismiss(self._filtered[event.option_index].id)

    def _open_selected(self) -> None:
        s = self._selected_session()
        if s is not None:
            self.dismiss(s.id)

    def on_key(self, event) -> None:
        if event.key in ("down", "up") and self._filtered:
            box = self.query_one("#session-list", OptionList)
            if event.key == "down":
                box.action_cursor_down()
            else:
                box.action_cursor_up()
            event.stop()
            event.prevent_default()

    @on(Button.Pressed, "#sess-open")
    def _btn_open(self) -> None:
        self._open_selected()

    @on(Button.Pressed, "#sess-new")
    def _btn_new(self) -> None:
        self.dismiss("__new__")

    @on(Button.Pressed, "#sess-del")
    def action_delete_selected(self) -> None:
        if self._on_delete is None:
            return
        s = self._selected_session()
        if s is None:
            return
        if self._on_delete(s.id):
            self._project_sessions = [x for x in self._project_sessions if x.id != s.id]
            self._all_sessions = [x for x in self._all_sessions if x.id != s.id]
            self._render_list(self.query_one("#session-filter", Input).value)

    @on(Button.Pressed, "#sess-scope")
    def _btn_scope(self) -> None:
        self._show_all = not self._show_all
        btn = self.query_one("#sess-scope", Button)
        btn.label = tr("Только этот проект") if self._show_all else tr("Все проекты")
        self._render_list(self.query_one("#session-filter", Input).value)

    @on(Button.Pressed, "#sess-close")
    def action_close(self) -> None:
        self.dismiss(None)


HELP = tr("""\
# ANIX Code

| Клавиши | Что делают |
|---|---|
| `Enter` | отправить |
| `Ctrl+J` | новая строка |
| `↑` / `↓` | история запросов |
| `Tab` | режим **Build** (правит код) / **Plan** (только читает и планирует) |
| `Esc` | остановить агента |
| `Ctrl+P` | выбрать проект (папку / репозиторий), клонировать с GitHub |
| `F2` | полный доступ вкл/выкл (агент не спрашивает разрешения) |
| `Ctrl+O` | модель и API-ключ |
| `Ctrl+N` | новый чат |
| `Ctrl+S` | переключение между чатами (поиск, удаление, все проекты) |
| `Alt+←` / `Alt+→` | быстро перелистать предыдущий / следующий чат |
| `Ctrl+T` | выбрать тему |
| `Alt+V` | вставить фото из буфера обмена (скриншот или файл) |
| `Ctrl+Q` | выход |

Быстрый ввод:
- `/` — список команд с подсказками (↑↓, Tab — дописать, Enter — выполнить)
- `!команда` — выполнить команду в терминале самому; агент увидит вывод
- `# текст` — записать правило в `AGENTS.md` («# используй pnpm, а не npm»)
- `Shift+Tab` или `Tab` — Build / Plan
- Фото в чат — `Alt+V` (или `Ctrl+V` со скриншотом), перетаскивание файла в окно, `@картинка.png` или `/image [путь]`

Ещё:
- `/init` — агент изучит проект и напишет `AGENTS.md` с правилами для себя
- `@путь` в запросе — прикрепить файл или папку (после `@` появятся подсказки: ↑↓, Enter/Tab)
- `/undo` — откатить правки файлов из последнего ответа агента (можно несколько раз подряд)
- `/compact` — сжать историю вручную (обычно это происходит само при заполнении контекста)
- `/project` — выбрать проект; клик по пути в шапке делает то же самое
- `/connect`, `/new`, `/sessions`, `/theme`, `/help`, `/exit`

Внизу справа видно, на сколько заполнен контекст модели. При 80% история сжимается автоматически.
При сбоях сети и лимитах запросов агент сам повторяет запрос до 4 раз.
Когда агент хочет изменить файл или выполнить команду, над полем ввода появляется строка:
`Enter` — разрешить, `Esc` — отклонить, текст + `Enter` — отклонить и объяснить, как надо.
Опасные команды (удаление, `git push --force`, форматирование…) подсвечиваются красным.
**Полный доступ** (`F2` или клик внизу справа): агент работает без вопросов.

Клик по карточке действия показывает diff или вывод команды.
Правила проекта для агента можно написать в `AGENTS.md` в корне проекта.
""")


class HelpScreen(ModalScreen[None]):
    BINDINGS = [("escape", "close", tr("Закрыть")), ("f1", "close", tr("Закрыть")), ("q", "close", tr("Закрыть"))]

    def __init__(self, commands_list: list | None = None) -> None:
        super().__init__()
        self.commands_list = commands_list or []

    def compose(self) -> ComposeResult:
        seen, rows = set(), []
        for c in self.commands_list:
            if c.description in seen and c.action:
                continue  # aliases (/clear, /models…) once
            seen.add(c.description)
            src = tr(" *(свой)*") if c.source != "builtin" else ""
            rows.append(f"| `/{c.name}` {c.args_hint} | {c.description}{src} |")
        table = "\n".join([tr("| Команда | Что делает |"), "|---|---|", *rows])
        with VerticalScroll(id="dialog"):
            yield Markdown(HELP + tr("\n## Команды\n\n") + table + "\n\n" + CUSTOM_HELP)
            yield Label(tr("Esc — закрыть"), classes="hint")

    def action_close(self) -> None:
        self.dismiss(None)


CUSTOM_HELP = tr("""\
## Свои команды

Положите Markdown-файл в `.anixcode/commands/имя.md` (для проекта) или в папку настроек
`commands/имя.md` (для всех проектов). Текст файла станет запросом агенту, `$ARGUMENTS` заменится
на всё, что написано после команды, `$1`, `$2` — на отдельные слова. Описание для подсказок:

```markdown
---
description: прогнать линтер и всё починить
---
Run the linter for $ARGUMENTS and fix every warning.
```
""")


class FolderTree(DirectoryTree):
    """Folders only, no hidden or junk folders."""

    def filter_paths(self, paths):
        out = []
        for p in paths:
            try:
                if p.is_dir() and not p.name.startswith(".") and p.name not in IGNORE_DIRS:
                    out.append(p)
            except OSError:
                continue
        return out


class ProjectScreen(ModalScreen[str | None]):
    """Pick the folder (repository) the agent works in: recent, found repos, browse, or git clone."""

    BINDINGS = [("escape", "cancel", tr("Отмена"))]

    def __init__(self, current: Path, recent: list[str]) -> None:
        super().__init__()
        self.current = current
        self.recent = [r for r in recent if Path(r).is_dir()]
        self._repos: list[Path] = []
        self.drive_list = projects.drives()

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Label(tr("Проект: в какой папке работать"), classes="dialog-title")
            with Horizontal(id="proj-row"):
                yield Input(value=str(self.current), placeholder=tr("Путь к папке или ссылка на git-репозиторий"),
                            id="proj-path")
                yield Button(tr("Открыть"), id="proj-open", variant="primary")
            yield Static(id="proj-status", classes="hint")
            with TabbedContent(id="proj-tabs"):
                with TabPane(tr("Недавние"), id="tab-recent"):
                    if self.recent:
                        yield OptionList(*[self._label(Path(r)) for r in self.recent], id="recent-list")
                    else:
                        yield Label(tr("Пока пусто: здесь появятся папки, которые вы открывали."), classes="hint")
                with TabPane(tr("Репозитории"), id="tab-repos"):
                    yield Label(tr("Ищу git-репозитории…"), id="repos-hint", classes="hint")
                    yield OptionList(id="repos-list")
                with TabPane(tr("Обзор"), id="tab-browse"):
                    with Horizontal(id="drive-row"):
                        yield Button(tr("Домой"), id="drive-home", classes="drive")
                        for i, d in enumerate(self.drive_list):
                            yield Button(str(d).rstrip("\\/") or "/", id=f"drive-{i}", classes="drive")
                    yield FolderTree(str(Path.home()), id="folder-tree")
            yield Label(tr("Кликните папку в дереве (она раскроется и подставится в строку) и нажмите «Открыть». "
                        "Ссылка https://github.com/… — склонировать. Esc — отмена."), classes="hint")

    @staticmethod
    def _label(p: Path) -> Text:
        mark = "● " if projects.is_git_repo(p) else "  "
        text = Text(mark, style="green")
        text.append(p.name or str(p), style="bold")
        text.append(f"   {p}", style="dim")
        return text

    def on_mount(self) -> None:
        self.query_one("#proj-path", Input).focus()
        self.query_one(FolderTree).root.expand()
        self.scan_repos()

    @on(Button.Pressed, ".drive")
    def _drive_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        target = Path.home() if bid == "drive-home" else self.drive_list[int(bid.split("-")[1])]
        tree = self.query_one(FolderTree)
        tree.path = target
        self._set_path(target)
        self.call_after_refresh(tree.root.expand)

    @work(exclusive=True, group="scan")
    async def scan_repos(self) -> None:
        repos = await asyncio.to_thread(projects.find_repos, projects.search_roots())
        self._repos = repos
        hint = self.query_one("#repos-hint", Label)
        box = self.query_one("#repos-list", OptionList)
        if not repos:
            hint.update(tr("Не нашёл репозиториев в Desktop, Documents, Projects и похожих папках. Используйте «Обзор»."))
            return
        hint.update(tr('Найдено: {0}', len(repos)))
        box.add_options([self._label(p) for p in repos])

    def _set_path(self, p: Path) -> None:
        self.query_one("#proj-path", Input).value = str(p)

    @on(OptionList.OptionSelected, "#recent-list")
    def _recent_picked(self, event: OptionList.OptionSelected) -> None:
        self._open(Path(self.recent[event.option_index]))

    @on(OptionList.OptionSelected, "#repos-list")
    def _repo_picked(self, event: OptionList.OptionSelected) -> None:
        self._open(self._repos[event.option_index])

    @on(DirectoryTree.DirectorySelected, "#folder-tree")
    def _folder_picked(self, event: DirectoryTree.DirectorySelected) -> None:
        self._set_path(Path(event.path))

    @on(Input.Submitted, "#proj-path")
    @on(Button.Pressed, "#proj-open")
    def _open_pressed(self) -> None:
        value = self.query_one("#proj-path", Input).value.strip().strip('"')
        if projects.GIT_URL.match(value) and not Path(value).exists():
            self.clone_repo(value)
            return
        self._open(Path(value).expanduser())

    def _open(self, p: Path) -> None:
        status = self.query_one("#proj-status", Static)
        if not p.is_dir():
            status.update(Text(tr('Нет такой папки: {0}', p), style="red"))
            return
        self.dismiss(str(p.resolve()))

    @work(exclusive=True, group="clone")
    async def clone_repo(self, url: str) -> None:
        status = self.query_one("#proj-status", Static)
        parent = self.current if not projects.is_unsuitable(self.current) and not projects.is_git_repo(self.current) \
            else Path.home() / "Projects"
        status.update(tr('Клонирую в {0}…', parent))
        try:
            target = await asyncio.to_thread(projects.clone, url, parent)
        except RuntimeError as e:
            status.update(Text(str(e), style="red"))
            return
        self.dismiss(str(target))

    def action_cancel(self) -> None:
        self.dismiss(None)
