"""Script để chuyển đổi giữa OpenAI API và Ollama local."""

import shutil
from pathlib import Path
import sys

def switch_to_ollama():
    """Chuyển sang sử dụng Ollama local."""
    src_dir = Path(__file__).parent
    
    original_file = src_dir / "llm_utils.py"
    backup_file = src_dir / "llm_utils_openai_backup.py"
    ollama_file = src_dir / "llm_utils_ollama.py"
    
    if not ollama_file.exists():
        print("❌ llm_utils_ollama.py không tồn tại!")
        return False
    
    # Backup current version
    if original_file.exists():
        shutil.copy2(original_file, backup_file)
        print(f"✅ Đã backup OpenAI version -> {backup_file}")
    
    # Switch to Ollama
    shutil.copy2(ollama_file, original_file)
    print(f"✅ Đã chuyển sang Ollama backend")
    
    return True


def switch_to_openai():
    """Chuyển về sử dụng OpenAI API."""
    src_dir = Path(__file__).parent
    
    original_file = src_dir / "llm_utils.py"
    backup_file = src_dir / "llm_utils_openai_backup.py"
    
    if not backup_file.exists():
        print("❌ Không tìm thấy OpenAI backup file!")
        return False
    
    # Restore OpenAI version
    shutil.copy2(backup_file, original_file)
    print(f"✅ Đã chuyển về OpenAI backend")
    
    return True


def show_status():
    """Hiển thị backend hiện tại."""
    src_dir = Path(__file__).parent
    original_file = src_dir / "llm_utils.py"
    
    if not original_file.exists():
        print("❌ llm_utils.py không tồn tại!")
        return
    
    content = original_file.read_text(encoding="utf-8")
    
    if "OLLAMA_BASE_URL" in content:
        print("🤖 Backend hiện tại: OLLAMA (Local)")
    elif "openai" in content:
        print("🌐 Backend hiện tại: OPENAI (API)")
    else:
        print("❓ Backend không xác định")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("🔄 LLM Backend Switcher")
        print("")
        print("Usage:")
        print("  python src/switch_llm_backend.py status")
        print("  python src/switch_llm_backend.py ollama")
        print("  python src/switch_llm_backend.py openai")
        print("")
        show_status()
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "status":
        show_status()
    elif command == "ollama":
        switch_to_ollama()
    elif command == "openai":
        switch_to_openai()
    else:
        print(f"❌ Lệnh không hợp lệ: {command}")