import os
import re
import shutil
import datetime

def aplicar_correcao_swift_segura():
    print("="*70)
    print(" DIAGNÓSTICO E CORREÇÃO CIRÚRGICA: SwiftRoute.py ")
    print("="*70)

    # --- 1. LOCALIZAÇÃO NATIVA INFALÍVEL ---
    try:
        import swift
        # O interpretador diz-nos exatamente onde a biblioteca está a correr
        swift_dir = os.path.dirname(swift.__file__)
        target_path = os.path.join(swift_dir, 'SwiftRoute.py')
        print(f"[Sistema] Biblioteca 'swift' localizada nativamente em:\n   -> {swift_dir}")
    except ImportError:
        print("[Aviso] Não foi possível importar 'swift' diretamente.")
        # Fallback para o caminho do PDF
        target_path = r"C:\Users\User\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\Lib\site-packages\swift\SwiftRoute.py"
        print(f"[Sistema] Tentando caminho de fallback indicado no documento...")

    if not os.path.exists(target_path):
        print(f"\n[ERRO CRÍTICO] O ficheiro não existe em:\n   -> {target_path}")
        print("Certifica-te que estás a executar isto dentro do ambiente virtual (uv) correto.")
        return

    # Teste de permissão de leitura/escrita
    if not os.access(target_path, os.W_OK):
        print(f"\n[ERRO DE PERMISSÃO] O script não tem direitos para modificar o ficheiro.")
        print("Por favor, executa o terminal como Administrador e tenta novamente.")
        return

    # --- 2. LEITURA DE CONTEÚDO ---
    with open(target_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # --- 3. VERIFICAÇÃO DE IDEMPOTÊNCIA (Já foi corrigido?) ---
    if "is_windows_abs = len(file_path)" in content and "self.path[10:]" in content:
        print("\n[INFO] A análise detetou que a correção já está aplicada neste ficheiro!")
        print("Nenhuma ação é necessária. O teu simulador já consegue lidar com caminhos de Windows.")
        return

    # --- 4. FINGERPRINT DO BUG (Busca da vulnerabilidade exata) ---
    # Expressão Regular extremamente estrita: Procura o elif, os comentários opcionais,
    # a linha do bug exato [9:] e o return. Apanha a indentação no group(1).
    regex_padrao = re.compile(
        r'^([ \t]+)elif self\.path\.startswith\([\'"]/retrieve/[\'"]\):.*?'
        r'self\.path\s*=\s*urllib\.parse\.unquote\(\s*self\.path\[9:\]\s*\).*?'
        r'return\n?',
        re.MULTILINE | re.DOTALL
    )

    match = regex_padrao.search(content)
    if not match:
        print("\n[ERRO DE SEGURANÇA] O bug exato 'self.path[9:]' não foi encontrado.")
        print("A biblioteca pode ter sido atualizada pelo autor original ou formatada de forma diferente.")
        print("Abortando qualquer modificação para garantir a integridade da biblioteca.")
        return

    indent = match.group(1)

    # --- 5. BLOCO DE SUBSTITUIÇÃO (Conforme documentação do PDF) ---
    bloco_corrigido = (
        f'{indent}elif self.path.startswith("/retrieve/"):\n'
        f'{indent}    # CORREÇÃO AUTOMATIZADA - CROSS-PLATFORM PATH PARSER\n'
        f'{indent}    import sys\n'
        f'{indent}    file_path = urllib.parse.unquote(self.path[10:])  # strip \'/retrieve/\'\n'
        f'{indent}    # Windows paths look like C:/... already absolute.\n'
        f'{indent}    # Unix paths look like home/...\n'
        f'{indent}    is_windows_abs = len(file_path) >= 2 and file_path[1] == ":"\n'
        f'{indent}    if not is_windows_abs:\n'
        f'{indent}        file_path = "/" + file_path\n'
        f'{indent}    self.path = file_path\n'
        f'{indent}    self.send_file_via_real_path()\n'
        f'{indent}    return\n'
    )

    # --- 6. GERAÇÃO DE BACKUP COM TIMESTAMP ABSOLUTO ---
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{target_path}.{timestamp}.bak"
    try:
        shutil.copyfile(target_path, backup_path)
        print(f"\n[BACKUP] Cópia de segurança criada:\n   -> {backup_path}")
    except Exception as e:
        print(f"\n[ERRO FATAL] Não foi possível criar o backup: {e}")
        return

    # --- 7. APLICAÇÃO DA CORREÇÃO ---
    novo_conteudo = content[:match.start()] + bloco_corrigido + content[match.end():]

    try:
        with open(target_path, 'w', encoding='utf-8') as f:
            f.write(novo_conteudo)
        print("\n" + "="*70)
        print(" [SUCESSO] BUG CORRIGIDO COM ÊXITO!")
        print(" O SwiftRoute.py agora recorta corretamente os 10 caracteres ('/retrieve/')")
        print(" e respeita letras de unidade de disco no Windows (C:/, D:/).")
        print("="*70)
    except Exception as e:
        print(f"\n[ERRO FATAL] Falha a escrever a correção no ficheiro: {e}")
        # Tenta reverter o backup automaticamente em caso de falha de escrita
        shutil.copyfile(backup_path, target_path)
        print("[SISTEMA] O ficheiro original foi restaurado via backup para evitar corrupção.")

if __name__ == "__main__":
    aplicar_correcao_swift_segura()