#!/bin/bash
set -eu
IMAGE_NAME="teamtalkassistant"
APP_DIR="$(pwd)/teamtalk_assistant"
OS=""

# ==============================
# Função: verificar se comando existe
# ==============================
command_exists() { command -v "$1" &>/dev/null; }

# ==============================
# Instalar Docker se não tiver
# ==============================
install_docker() {
    echo "[!] Docker não encontrado. Instalando..."
    . /etc/os-release || { echo "Não foi possível detectar o sistema."; exit 1; }
    OS=$ID

    if [[ "$OS" =~ (debian|ubuntu) ]]; then
        apt update
        apt install -y apt-transport-https ca-certificates curl gnupg lsb-release
        mkdir -p /usr/share/keyrings
        curl -fsSL https://download.docker.com/linux/$OS/gpg | gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg
        echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] \
              https://download.docker.com/linux/$OS $(lsb_release -cs) stable" > /etc/apt/sources.list.d/docker.list
        apt update
        apt install -y docker-ce docker-ce-cli containerd.io
        if command_exists systemctl; then
            systemctl enable --now docker
        else
            service docker start || true
        fi
        echo "[OK] Docker instalado e rodando."
    else
        echo "Sistema operacional não suportado."
        exit 1
    fi
}

# ==============================
# Preparar build context
# ==============================
prepare_build() {
    echo "[+] Preparando diretório de build..."
    mkdir -p ./docker_build
    cp -r "${APP_DIR}/." ./docker_build/

    cat > ./docker_build/Dockerfile <<'EOF'
FROM python:3.11-bullseye
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
WORKDIR /app

COPY . .

RUN pip install --no-cache-dir psutil requests

CMD ["python", "teamtalk_assistant.py"]
EOF
}

# ==============================
# Construir imagem
# ==============================
build_image() {
    trap 'rm -rf ./docker_build' EXIT
    prepare_build
    echo "[+] Construindo imagem '${IMAGE_NAME}:latest'..."
    docker build -t "${IMAGE_NAME}:latest" ./docker_build
    echo "[OK] Imagem '${IMAGE_NAME}:latest' construída com sucesso!"
}

# ==============================
# Criar container (instância do bot)
# ==============================
create_container() {
    read -rp "Nome do novo container: " CONTAINER_NAME
    [[ -z "$CONTAINER_NAME" ]] && { echo "[ERRO] Nome inválido."; exit 1; }

    CONTAINER_DIR="$(pwd)/${CONTAINER_NAME}"
    mkdir -p "${CONTAINER_DIR}"
    cp -r "${APP_DIR}/." "${CONTAINER_DIR}/"

    echo "[+] Criando container '${CONTAINER_NAME}'..."
    docker run -d \
        --name "$CONTAINER_NAME" \
        --restart unless-stopped \
        -v "${CONTAINER_DIR}:/app" \
        --network host \
        "${IMAGE_NAME}:latest"

    echo "[OK] Container '${CONTAINER_NAME}' iniciado e configurado pra iniciar com o sistema."
}

# ==============================
# Atualizar container existente
# ==============================
update_container() {
    read -rp "Nome do container pra atualizar: " CONTAINER_NAME
    [[ -z "$CONTAINER_NAME" ]] && { echo "[ERRO] Nome inválido."; exit 1; }

    echo "[+] Atualizando container '${CONTAINER_NAME}'..."
    docker stop "$CONTAINER_NAME" || true
    docker rm "$CONTAINER_NAME" || true
    docker run -d \
        --name "$CONTAINER_NAME" \
        --restart unless-stopped \
        -v "$(pwd)/${CONTAINER_NAME}:/app" \
        --network host \
        "${IMAGE_NAME}:latest"
    echo "[OK] '${CONTAINER_NAME}' atualizado e reiniciado."
}

# ==============================
# Checar docker
# ==============================
if ! command_exists docker; then
    install_docker
fi

if command_exists systemctl; then
    systemctl is-active --quiet docker || systemctl start docker
else
    service docker start || true
fi

# ==============================
# Menu principal
# ==============================
echo "========== TeamTalk Assistant Setup =========="
echo "1) Construir imagem Docker"
echo "2) Criar novo container (bot)"
echo "3) Atualizar container existente"
echo "0) Sair"
echo "=============================================="
read -rp "Escolha uma opção: " opt

case "$opt" in
    1|[Bb][Uu][Ii][Ll][Dd]) build_image ;;
    2|[Cc][Rr][Ii][Aa][Rr]) create_container ;;
    3|[Aa][Tt][Uu][Aa][Ll][Ii][Zz][Aa][Rr]) update_container ;;
    0|[Ss][Aa][Ii][Rr]) echo "Saindo..."; exit 0 ;;
    *) echo "Opção inválida."; exit 1 ;;
esac
