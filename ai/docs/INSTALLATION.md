# Установка, обновление и диагностика

## Windows: готовый комплект
Скачайте `CDDA-AI-Setup.exe` со страницы [Releases](https://github.com/Peromin23/Cataclysm-DDA-AI/releases). Выберите новый отдельный каталог, CPU или совместимый NVIDIA backend (в манифесте v0.2.2: cpu, cu126, cu130). Драйвер NVIDIA устанавливается отдельно. Установщик проверяет SHA-256 пакетов, создаёт изолированное окружение, проверяет GUI и записывает active.json. Git и заранее установленный Python не требуются. Требуется сеть при первой установке/обновлении и свободное место (проверяется минимум 3 ГиБ; фактически может потребоваться больше). EXE не подписан. Не запускайте от администратора.

Обновление выполняется вручную после остановки Studio. Сохраните резервную копию `data/` (настройки, миры, checkpoint, демонстрации). Не удаляйте активный комплект и файл системной блокировки. Старые версии сохраняются. При сбое до активации прежний active.json не заменяется; пользовательские файлы и активация не образуют единую транзакцию. Старому установщику v1.0 требуется однократная замена новым EXE. SHA-256 подтверждает целостность относительно манифеста издателя, не независимую подпись.

## Ручная установка разработчика
Скачайте совместимые архивы Game и Agent из одного манифеста релиза или используйте shallow sparse clone:
```powershell
git clone --depth 1 --filter=blob:none --sparse --single-branch -b feature/ai-environment https://github.com/Peromin23/Cataclysm-DDA-AI.git
cd Cataclysm-DDA-AI
git sparse-checkout set ai
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ai/requirements-environment.txt pillow
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe ai/tools/agent_gui.py
```
Для GPU используйте совместимый индекс PyTorch и проверяйте `torch.cuda.is_available()`. Обычная CDDA без AI Bridge не подходит. Укажите EXE из распакованного целиком архива игры. Для компиляции см. [BRIDGE.md](BRIDGE.md). Полная история upstream очень велика; для сборки можно использовать shallow clone без sparse.

## Диагностика
- SmartScreen: проверьте издателя и источник; не отключайте системную защиту.
- early EOF при clone: проверьте сеть и диск; повторите в новом каталоге с `git -c http.version=HTTP/1.1 clone ...`.
- GPU недоступен: проверьте драйвер, backend и версию torch; начните с CPU.
- Ошибка порта: проверьте диапазон обучающих и оценочных экземпляров, остановите конфликтующий менеджер.
- Ошибка checkpoint: сверяйте архитектуру, manifest, форму кадров и режим resume; не загружайте неизвестные файлы.
- Если установка не завершилась, сохраните лог и версии компонентов; не удаляйте пользовательские данные.

[Studio](AGENT_GUI.md) · [Первое обучение](USER_GUIDE.md) · [Безопасность](SAFETY.md) · [Статус](STATUS.md)
