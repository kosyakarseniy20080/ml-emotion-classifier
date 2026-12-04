import os
import sys
import importlib.util

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Путь к папке server (она внутри app)
server_dir = os.path.join(BASE_DIR, "app", "server")
server_main_path = os.path.join(server_dir, "main.py")

if not os.path.exists(server_main_path):
    print(f"❌ Файл не найден: {server_main_path}")
    sys.exit(1)

# ВАЖНО: Добавляем папку server в пути поиска ПЕРЕД импортом
sys.path.insert(0, server_dir)

# Теперь загружаем модуль
spec = importlib.util.spec_from_file_location("server_main", server_main_path)
server_module = importlib.util.module_from_spec(spec)
sys.modules["server_main"] = server_module
spec.loader.exec_module(server_module)

app = server_module.app

import uvicorn

if __name__ == "__main__":
    print(f"📂 Server directory added to path: {server_dir}")
    print(f"📄 Loading module from: {server_main_path}")
    print("✅ Модули загружены!")
    print("🚀 Запускаю сервер на http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)