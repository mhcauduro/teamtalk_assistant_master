"""
 MHC Assistant. Um bot para interagir com modelos de IA no TeamTalk.
 Utiliza uma API base compatível com /chat/completions.
 Ex: Groq, Openai, Open Router, ETC...
 Funciona utilizando a API teamtalk.py do Carter Temm.
 Autor: MHC.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import re
from collections import deque
from queue import Queue, Empty
import logging
from logging.handlers import RotatingFileHandler
from typing import Deque, Dict, List, Tuple
import requests
import teamtalk


# Logger
def _make_logger(log_file: str, max_mb: int) -> logging.Logger:
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("ttbot")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(
        log_file, maxBytes=max_mb * 1024 * 1024, backupCount=1, encoding="utf-8"
    )
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    handler.setFormatter(fmt)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False
    return logger


# Worker GPT
class GPTWorker(threading.Thread):
    """Worker único para chamadas ao modelo (fila -> resposta)."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        system_prompt: str,
        history_ref: List[dict],
        history_lock: threading.Lock,
        in_q: Queue,
        out_q: Queue,
        log: logging.Logger,
        stop_event: threading.Event,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        request_timeout_connect: float = 5.0,
        request_timeout_read: float = 10.0,
    ):
        super().__init__(name="GPTWorker", daemon=True)
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.system_prompt = system_prompt
        self._pairs_since_save = 0
        self._history_autosave_every = 10  # salva a cada 10 pares user/assistant
        self.history = history_ref
        self.history_lock = history_lock
        self.in_q = in_q
        self.out_q = out_q
        self.log = log
        self.stop_event = stop_event
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.t_connect = request_timeout_connect
        self.t_read = request_timeout_read
        self.session: requests.Session | None = None

    def _ensure_session(self):
        """
        Garante que a sessão HTTP esteja ativa e aquecida.
        Mantém conexões persistentes (keep-alive) e reduz latência pós-ocioso.
        """
        if self.session is not None:
            return

        s = requests.Session()
        s.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        })

        # Mantém um pequeno pool de conexões ativas
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=1)
        s.mount("http://", adapter)
        s.mount("https://", adapter)

        # Aquece a conexão (sem quebrar caso a API não suporte /models)
        try:
            s.get(f"{self.api_base}/models", timeout=(2, 2))
        except Exception:
            pass

        self.session = s

    def _save_pair(self, user_msg: str, assistant_msg: str, trim_to: int = 50):
        with self.history_lock:
            self.history.append({"role": "user", "content": user_msg})
            self.history.append({"role": "assistant", "content": assistant_msg})
            if len(self.history) > trim_to:
                self.history[:] = [self.history[0], *self.history[-(trim_to - 1) :]]

    def _atomic_dump_history(self):
        try:
            os.makedirs("data", exist_ok=True)
            tmp = "data/history.json.tmp"
            final = "data/history.json"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.history, f, ensure_ascii=False, indent=2)
            os.replace(tmp, final)  # atômico em POSIX e OK no Windows 10+
        except Exception:
            pass

    def run(self):
        self._ensure_session()  # mantém sessão viva e pronta
        last_ping = time.time()
        while not self.stop_event.is_set():
            try:
                # Acorda rápido pra pegar a fila, mas sem loop busy
                item = self.in_q.get(timeout=0.05)
            except Empty:
                # Faz um keep-alive leve a cada 30 segundos
                now = time.time()
                if now - last_ping > 30:
                    try:
                        self.session.get(f"{self.api_base}/models", timeout=(2, 2))
                    except Exception:
                        pass
                    last_ping = now
                continue

            if item is None:
                break

            text, ctx = item
            try:
                with self.history_lock:
                    messages = [{"role": "system", "content": self.system_prompt}]
                    for m in self.history:
                        if m.get("role") != "system":
                            messages.append(m)
                    messages.append({"role": "user", "content": text})

                payload = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }

                for attempt in range(3):
                    try:
                        r = self.session.post(
                            f"{self.api_base}/chat/completions",
                            json=payload,
                            timeout=(self.t_connect, self.t_read),
                        )
                        if r.status_code in (429,) or r.status_code >= 500:
                            time.sleep(1.2 * (attempt + 1))
                            continue
                        break
                    except requests.exceptions.Timeout:
                        if attempt < 2:
                            time.sleep(1.2 * (attempt + 1))
                            continue
                        raise

                if r.status_code == 401:
                    reply = "API key inválida."
                elif r.status_code == 429:
                    reply = "Rate limit atingido."
                elif r.status_code >= 500:
                    reply = "Serviço de IA instável."
                elif r.status_code == 400:
                    reply = f"Requisição inválida: {r.text[:160]}"
                elif r.status_code != 200:
                    reply = f"Erro API ({r.status_code}): {r.text[:160]}"
                else:
                    data = r.json()
                    msg = data.get("choices", [{}])[0].get("message", {})
                    reply = (msg.get("content") or "Sem resposta.").strip()

                self._save_pair(text, reply)
                self._pairs_since_save += 1
                if self._pairs_since_save >= self._history_autosave_every:
                    self._atomic_dump_history()
                    self._pairs_since_save = 0

                self.out_q.put((reply, ctx))

            except Exception as e:
                self.log.exception("Erro no GPTWorker: %r", e)
                self.out_q.put((f"Erro: {e}", ctx))
            finally:
                try:
                    self.in_q.task_done()
                except Exception:
                    pass


# Bot Principal
class GPTTeamTalkBot:
    SEND_DELAY_SEC = 0.15 # Delay entre o envio de mensagens.
    SEND_CHUNK = 500 # Limite de caracteres por mensagem.

    def __init__(self, config_path: str = "config.json"):
        self.cfg = self._load_config(config_path)
        self.server = self.cfg.get("server")
        self.tcp_port = int(self.cfg.get("tcp_port", 10333))
        self.username = self.cfg.get("username", "")
        self.password = self.cfg.get("password", "")
        self.nickname = self.cfg.get("nickname", "GPTBot")
        self.channel_path = self.cfg.get("channel_path", "")
        self.channel_password = self.cfg.get("channel_password", "")
        self.client_name = self.cfg.get("client_name", "MHC Assistant")
        self.mention = (self.cfg.get("mention", "@gpt")).strip()

        self.api_base = self._resolve_env(
            self.cfg.get("api_base", "https://api.groq.com/openai/v1")
        ).rstrip("/")
        self.api_key = os.getenv("GROQ_API_KEY") or self._resolve_env(
            self.cfg.get("api_key", "")
        )
        self.model = self._resolve_env(self.cfg.get("model", "llama-3.1-8b-instant"))
        self.temperature = float(self.cfg.get("temperature", 0.7))
        self.max_tokens = int(self.cfg.get("max_tokens", 4096))

        if not self.server or not self.api_key:
            raise SystemExit("config.json precisa de 'server' e 'api_key' (ou GROQ_API_KEY).")

        self.system_prompt = self.cfg.get(
            "prompt", "Você é um assistente direto e técnico. Responda de forma sucinta e útil."
        )

        log_file = self.cfg.get("log_file", os.path.join("data", "bot.log"))
        max_mb = int(self.cfg.get("log_max_mb", 5))
        self.log = _make_logger(log_file, max_mb)

        self.tt = teamtalk.TeamTalkServer(self.server, self.tcp_port)
        self.connected = False
        self.logged_in = False

        self._stop_flag = threading.Event()
        self._history_lock = threading.Lock()
        self.chat_history = self._load_history()

        self._to_gpt_q: Queue = Queue(maxsize=64)
        self._from_gpt_q: Queue = Queue(maxsize=64)

        # buffers de entrada por (uid, mtype, chanid)
        self._recv_buffer: Dict[Tuple[int, int, int], List[str]] = {}
        self._recv_lock = threading.Lock()
        self._recv_timers: Dict[Tuple[int, int, int], threading.Timer] = {}

        self.gpt_worker = GPTWorker(
            api_base=self.api_base,
            api_key=self.api_key,
            model=self.model,
            system_prompt=self.system_prompt,
            history_ref=self.chat_history,
            history_lock=self._history_lock,
            in_q=self._to_gpt_q,
            out_q=self._from_gpt_q,
            log=self.log,
            stop_event=self._stop_flag,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        self.gpt_worker.start()

        # Thread de envio (Sender) + Outbox GPT
        self._send_q: Queue[Tuple[int, str, int, int]] = Queue(maxsize=256)  # (msg_type, text, to_uid, chanid)
        self._sender_stop = threading.Event()
        self._sender = threading.Thread(target=self._sender_loop, name="Sender", daemon=True)
        self._sender.start()

        self._outbox_stop = threading.Event()
        self._outbox = threading.Thread(target=self._outbox_loop, name="Outbox", daemon=True)
        self._outbox.start()

        self._flood_tracker: Dict[int, Deque[float]] = {}
        self._start_time = time.time()
        self._reconnect_delay_sec = 2.0

        self._join_target = self._normalize_channel_path(self.channel_path)
        self._join_attempted = False

        self._wire_events()
        self.log.info("Bot iniciado para %s:%s", self.server, self.tcp_port)

    # Config & histórico
    def _resolve_env(self, value: str) -> str:
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            return os.getenv(value[2:-1], "")
        return value

    def _load_config(self, path: str):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        raise SystemExit("Arquivo de configuração não encontrado.")

    def _history_path(self) -> str:
        os.makedirs("data", exist_ok=True)
        return os.path.join("data", "history.json")

    def _load_history(self):
        p = self._history_path()
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    if data[0].get("role") != "system":
                        data.insert(0, {"role": "system", "content": self.system_prompt})
                    return data
            except Exception as e:
                self.log.warning("Erro ao ler histórico: %r", e)
        return [{"role": "system", "content": self.system_prompt}]

    def _save_history(self):
        try:
            with self._history_lock:
                with open(self._history_path(), "w", encoding="utf-8") as f:
                    json.dump(self.chat_history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.log.warning("Falha ao salvar histórico: %r", e)

    #  Eventos TeamTalk
    def _wire_events(self):
        @self.tt.subscribe("messagedeliver")
        def _on_message(server, params):
            try:
                mtype = int(params.get("type", 0))
                srcuserid = int(params.get("srcuserid", 0))
                chanid = int(params.get("chanid", 0)) if params.get("chanid") else 0
                content = (params.get("content") or "")

                if self.tt.me and srcuserid == self.tt.me.get("userid"):
                    return

                if self._check_flood(srcuserid):
                    self.log.warning("Flood detectado do UID %d", srcuserid)
                    return

                content = content.replace("\r\n", "\n").replace("\r", "\n").strip()
                if not content:
                    return
                content = content.replace("\0", "").replace("\x00", "")

                # Comandos têm prioridade e não exigem menção
                lowered_all = content.lower()
                if lowered_all.startswith(("/ajuda", "/historico", "/status", "/reset", "/restart")):
                    if self._handle_commands(lowered_all, mtype, chanid, srcuserid):
                        return

                if mtype == teamtalk.CHANNEL_MSG:
                    if not self._is_mentioned(content):
                        return
                    content_no_mention = self._strip_mention(content)
                    self._buffer_incoming(srcuserid, content_no_mention, teamtalk.CHANNEL_MSG, chanid)
                    return

                elif mtype == teamtalk.USER_MSG:
                    content_no_mention = self._strip_mention(content)
                    self._buffer_incoming(
                        srcuserid,
                        content_no_mention or content,
                        teamtalk.USER_MSG,
                        0
                    )
                    return

                else:
                    return

            except Exception as e:
                self.log.exception("Erro ao processar mensagem: %r", e)

        @self.tt.subscribe("accepted")
        def _on_login_ok(server, params):
            self.logged_in = True
            self.log.info("Login OK em %s:%s", self.server, self.tcp_port)
            try:
                self.tt.change_status(0, "envie /ajuda para ver comandos")
            except Exception as e:
                self.log.warning("Falha ao definir status: %r", e)
            self._join_attempted = False

    # Loop de conexão
    def connect_and_loop(self):
        while not self._stop_flag.is_set():
            try:
                self.tt.connect()
                self.connected = True
                self.tt.login(self.nickname, self.username, self.password, self.client_name)

                def _tick(*_):
                    self._maybe_join_channel()
                    return

                self.tt.handle_messages(timeout=0.5, callback=_tick)

            except teamtalk.TeamTalkError as e:
                self.log.warning(
                    "TeamTalkError: code=%s msg=%s args=%r",
                    getattr(e, "number", getattr(e, "code", "?")),
                    getattr(e, "message", None),
                    getattr(e, "args", None),
                )
            except Exception as e:
                self.log.error("Erro de conexão/loop: %r", e)

            if self._stop_flag.is_set():
                break
            self.connected = self.logged_in = False
            self._try_reconnect()

    def _try_reconnect(self):
        delay = self._reconnect_delay_sec
        for attempt in range(1, 10):
            if self._stop_flag.is_set():
                return
            self.log.info("Aguardando reconexão (tentativa %d)...", attempt)
            time.sleep(delay)
            delay = min(delay * 1.5, 30.0)
        self.log.error("Não foi possível reconectar após várias tentativas.")

    # Join por caminho (/a/b/)
    def _normalize_channel_path(self, p: str) -> str:
        p = (p or "").strip()
        if not p:
            return ""
        p = p.strip("/")
        return f"/{p}/"

    def _maybe_join_channel(self):
        if self._join_attempted:
            return
        if not self._join_target:
            self._join_attempted = True
            return
        try:
            if getattr(self.tt, "logging_in", False):
                return
            if not self.tt.channels or not self.tt.users:
                return
        except Exception:
            return

        target = self._join_target
        chan = next(
            (c for c in self.tt.channels if (c.get("channel") or "").strip() == target), None
        )
        if not chan:
            chan = next(
                (c for c in self.tt.channels if (c.get("channel") or "").strip().lower() == target.lower()),
                None,
            )

        if chan:
            try:
                self.tt.join(chan, password=self.channel_password)
                self.log.info("Entrando no canal '%s' (id=%s)", chan["channel"], chan["chanid"])
                self._join_attempted = True
                return
            except Exception as e:
                self.log.warning("Falha ao entrar no canal %r (id=%s): %r",
                                 chan.get("channel"), chan.get("chanid"), e)
        else:
            disponiveis = [c.get("channel") for c in self.tt.channels if c.get("channel")]
            self.log.warning("Canal %r não encontrado. Canais disponíveis: %s", target, disponiveis)

        try:
            root = next((c for c in self.tt.channels if c.get("chanid") == 1), None)
            if root:
                self.tt.join(root["chanid"])
                self.log.info("Entrando no canal raiz (ID=1).")
        except Exception as e:
            self.log.warning("Falha ao entrar no canal raiz: %r", e)
        finally:
            self._join_attempted = True

    # AntiFlood & comandos
    def _check_flood(self, uid: int) -> bool:
        try:
            if self._is_admin(uid):
                return False
        except Exception:
            pass
        now = time.time()
        q = self._flood_tracker.setdefault(uid, deque(maxlen=5))
        q.append(now)
        return len(q) >= 5 and (now - q[0]) < 5

    def _handle_commands(self, text: str, mtype: int, cid: int, uid: int) -> bool:
        # /ajuda -> uma mensagem única
        if text.startswith("/ajuda"):
            help_msg = (
                "/ajuda — mostra a lista de comandos.\n"
                "Use @gpt na mensagem pra falar comigo no canal.\n"
                "/reset — limpa a memória e apaga o histórico salvo.\n"
                "/historico [n] — mostra as últimas n entradas do histórico (admin).\n"
                "/status — mostra uptime, modelo e conexão (admin).\n"
                "/restart — reinicia o bot com segurança (admin)."
            )
            self._send_text(help_msg, mtype, to_user_id=uid, channel_id=cid)
            return True

        if text.startswith("/reset"):
            with self._history_lock:
                self.chat_history.clear()
                self.chat_history.append({"role": "system", "content": self.system_prompt})
            try:
                p = self._history_path()
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
            try:
                while True:
                    self._to_gpt_q.get_nowait()
                    self._to_gpt_q.task_done()
            except Empty:
                pass
            try:
                while True:
                    self._from_gpt_q.get_nowait()
                    self._from_gpt_q.task_done()
            except Empty:
                pass
            self._send_text("🧠 Memória resetada (histórico apagado e contexto limpo).", mtype, to_user_id=uid, channel_id=cid)
            return True

        if text.startswith("/status"):
            uptime = time.strftime("%Hh%Mm%Ss", time.gmtime(time.time() - self._start_time))
            msg = f"Online há {uptime}\nModelo: {self.model}\nConectado: {self.connected}"
            self._send_text(msg, mtype, to_user_id=uid, channel_id=cid)
            return True

        if text.startswith("/historico"):
            if not self._is_admin(uid):
                self._send_text("Sem permissão.", mtype, to_user_id=uid, channel_id=cid)
                return True
            try:
                n = int(text.split(" ", 1)[1])
            except Exception:
                n = 5
            n = max(1, min(n, 50))
            with self._history_lock:
                ult = self.chat_history[-n:]
            lines = [f"{i+1}. {m['role']}: {m['content'][:120]}" for i, m in enumerate(ult)]
            out = "\n".join(lines) if lines else "(vazio)"
            self._send_text(out, mtype, to_user_id=uid, channel_id=cid)
            return True

        if text.startswith("/restart"):
            if not self._is_admin(uid):
                self._send_text("Sem permissão.", mtype, to_user_id=uid, channel_id=cid)
                return True
            self._send_text("Reiniciando...", mtype, to_user_id=uid, channel_id=cid)
            self._restart()
            return True

        return False

    # Envio & recepção
    def _dispatch_question(self, q: str, tp: int, cid: int = 0, to_uid: int = 0):
        q = (q or "").strip()
        if not q:
            self._send_text("Manda algo além da menção ", tp, to_user_id=to_uid, channel_id=cid)
            return
        ctx = (tp, cid, to_uid)
        try:
            self._to_gpt_q.put_nowait((q, ctx))
        except Exception:
            self._send_text(
                "Tô processando muita coisa, tenta de novo em alguns segundos.",
                tp,
                to_user_id=to_uid,
                channel_id=cid,
            )

    def _buffer_incoming(self, uid: int, msg: str, mtype: int, chanid: int):
        """Acumula pedaços de mensagens do mesmo usuário/contexto e despacha em lote."""
        msg = (msg or "").strip()
        if not msg:
            return
        key = (uid, mtype, chanid)
        with self._recv_lock:
            self._recv_buffer.setdefault(key, []).append(msg)
            told = self._recv_timers.pop(key, None)
            if told:
                try:
                    told.cancel()
                except Exception:
                    pass
            t = threading.Timer(0.15, lambda: self._flush_incoming(uid, mtype, chanid))
            t.daemon = True  # importante pra não travar shutdown
            self._recv_timers[key] = t
            t.start()

    def _flush_incoming(self, uid: int, mtype: int, chanid: int):
        """Concatena e envia para o GPTWorker depois que parar de chegar pedaço."""
        key = (uid, mtype, chanid)
        with self._recv_lock:
            parts = self._recv_buffer.pop(key, [])
            self._recv_timers.pop(key, None)
        if not parts:
            return
        full_msg = " ".join(parts)
        MAX_INPUT_LEN = 8000
        if len(full_msg) > MAX_INPUT_LEN:
            full_msg = full_msg[:MAX_INPUT_LEN]
            self._send_text("⚠️ mensagem muito longa, cortei o restante.", mtype, to_user_id=uid, channel_id=chanid)
        if mtype == teamtalk.USER_MSG:
            self._dispatch_question(full_msg, mtype, 0, uid)
        else:
            self._dispatch_question(full_msg, mtype, chanid, 0)

    def _send_text(self, text: str, msg_type: int, to_user_id: int = 0, channel_id: int = 0):
        """Enfileira saída; envio real acontece no Sender."""
        if not text or not text.strip():
            return
        try:
            self._send_q.put_nowait((msg_type, text, to_user_id, channel_id))
        except Exception:
            self.log.warning("send_q cheia; drop de saída")

    def _sanitize_for_teamtalk(self, text: str) -> str:
        """
        Escapa o conteúdo para o comando 'message' do TeamTalk.
        - Normaliza CR/LF
        - Remove NULs
        - Escapa barra invertida e aspas
        - Converte \n em literal \\n (uma linha lógica por comando)
        """
        if not text:
            return ""
        safe = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").replace("\0", "")
        # ordem importa: primeiro barra, depois aspas, depois \n
        safe = (safe
                .replace("\\", "\\\\")
                .replace('"', '\\"')
                .replace("\n", "\\n"))
        return safe.strip()

    def _chunk_by_bytes(self, text: str, max_bytes: int) -> List[str]:
        """Divide a resposta em mais de uma mensagem, se passar do limite de caracteres."""
        if not text:
            return []
        out: List[str] = []
        enc = text.encode("utf-8")
        n = len(enc)
        i = 0

        slack = max(32, int(0.08 * max_bytes))
        slack = min(slack, max_bytes // 3)

        while i < n:
            j = min(i + max_bytes, n)

            # garantir fronteira UTF-8
            while j > i and (enc[j - 1] & 0xC0) == 0x80:
                j -= 1
            if j <= i:
                j = min(i + max_bytes, n)
                while j > i and (enc[j - 1] & 0xC0) == 0x80:
                    j -= 1
                if j <= i:
                    j = i + 1

            window_bytes = enc[i:j]
            window = window_bytes.decode("utf-8", errors="ignore")

            # Só tenta recuar para separador SE ainda houver mais conteúdo após j.
            # (Ou seja, estamos no meio; precisamos mesmo quebrar.)
            if j < n:
                last_sep_pos = max(window.rfind("\\n"), window.rfind(" "))
                if last_sep_pos >= 0:
                    sep_len_bytes = len(window[:last_sep_pos].encode("utf-8"))
                    if j - (i + sep_len_bytes) <= slack and sep_len_bytes > 0:
                        j = i + sep_len_bytes
                        window_bytes = enc[i:j]
                        window = window_bytes.decode("utf-8", errors="ignore")

            out.append(window)
            i = j

            # pular espaços no buffer bruto (mantém chunks mais limpos)
            while i < n and enc[i:i+1] in (b" ",):
                i += 1

        return out

    def _sender_loop(self):
        """Thread dedicada a enviar texto para o TT, com throttle e sem travar o loop principal."""
        try:
            while not self._sender_stop.is_set():
                try:
                    msg_type, text, to_uid, chanid = self._send_q.get(timeout=0.2)
                except Empty:
                    continue
                try:
                    if not text:
                        continue

                    # 1) sanitiza inteiro
                    sanitized = self._sanitize_for_teamtalk(text)

                    # 2) quebra por BYTES (UTF-8)
                    chunks = self._chunk_by_bytes(sanitized, max_bytes=self.SEND_CHUNK)

                    # 3) envia cada pedaço
                    for chunk in chunks:
                        payload = chunk  # sem contador

                        try:
                            if msg_type == teamtalk.USER_MSG and to_uid:
                                self.tt.user_message(to_uid, payload)
                            elif msg_type == teamtalk.CHANNEL_MSG:
                                if chanid:
                                    self.tt.channel_message(payload, to=chanid)
                                else:
                                    self.tt.channel_message(payload)
                            else:
                                if to_uid:
                                    self.tt.user_message(to_uid, payload)
                                else:
                                    self.tt.channel_message(payload)
                        except Exception as e:
                            self.log.warning(
                                "Falha ao enviar chunk: code=%s msg=%s args=%r",
                                getattr(e, "code", "?"),
                                getattr(e, "message", None),
                                getattr(e, "args", None),
                            )
                        time.sleep(self.SEND_DELAY_SEC)
                finally:
                    try:
                        self._send_q.task_done()
                    except Exception:
                        pass
        except Exception as e:
            self.log.exception("Sender loop crashou: %r", e)

    def _outbox_loop(self):
        while not self._outbox_stop.is_set():
            try:
                reply, ctx = self._from_gpt_q.get(timeout=0.2)
            except Empty:
                continue
            try:
                tp, cid, to_uid = ctx
                self._send_text(reply, tp, to_user_id=to_uid, channel_id=cid)
            finally:
                try:
                    self._from_gpt_q.task_done()
                except Exception:
                    pass

    # Utilitários
    def _is_admin(self, uid: int) -> bool:
        try:
            user = self.tt.get_user(uid)
            return bool(user and int(user.get("usertype", 0)) == teamtalk.USERTYPE_ADMIN)
        except Exception:
            return False

    def _is_mentioned(self, text: str) -> bool:
        """
        Retorna True se a menção (ex.: '@gpt') aparecer em qualquer parte da mensagem.
        """
        if not text:
            return False
        m = re.escape(self.mention)
        return re.search(rf'(?i)(?<!\w){m}(?!\w)', text) is not None

    def _strip_mention(self, text: str) -> str:
        """
        Remove TODAS as ocorrências da menção em qualquer posição, tolerando pontuação logo após,
        e normaliza espaços/pontuação residual.
        """
        if not text:
            return ""
        m = re.escape(self.mention)
        pattern = rf'(?i)(?<!\w){m}(?!\w)(?:\s*[:,.;!?–—-])?'
        out = re.sub(pattern, ' ', text)
        out = re.sub(r'\s{2,}', ' ', out)
        out = re.sub(r'\s+([,.;!?])', r'\1', out)
        return out.strip()

    # Encerramento
    def stop(self):
        if self._stop_flag.is_set():
            return
        self._stop_flag.set()
        try:
            # parar sender/outbox
            try:
                self._sender_stop.set()
            except Exception:
                pass
            try:
                self._outbox_stop.set()
            except Exception:
                pass
            # dá um nudge nas filas
            try:
                self._send_q.put_nowait((teamtalk.USER_MSG, "", 0, 0))
            except Exception:
                pass
            try:
                self._to_gpt_q.put_nowait(None)
            except Exception:
                pass

            # fecha sessão HTTP se existir
            try:
                if getattr(self.gpt_worker, "session", None) is not None:
                    self.gpt_worker.session.close()
            except Exception:
                pass

            # cancelar timers de buffer
            try:
                with self._recv_lock:
                    for t in self._recv_timers.values():
                        try:
                            t.cancel()
                            t.join(timeout=0.2)
                        except Exception:
                            pass
                    self._recv_timers.clear()
            except Exception:
                pass

            # desconecta TT
            try:
                self.tt.disconnect()
            except Exception:
                pass

            # join threads
            try:
                self.gpt_worker.join(timeout=5.0)
            except Exception:
                pass
            try:
                self._sender.join(timeout=3.0)
            except Exception:
                pass
            try:
                self._outbox.join(timeout=3.0)
            except Exception:
                pass
        finally:
            self._save_history()

    def _restart(self):
        """
        Relança um novo processo e encerra o atual com segurança.
        Evita exec* a partir de threads; usa spawn + _exit(0).
        """
        try:
            python = sys.executable
            args = [python] + sys.argv
            subprocess.Popen(args, close_fds=(os.name != "nt"))
            self.log.info("Novo processo lançado: %s", args)
        except Exception as e:
            self.log.exception("Falha ao relançar: %r", e)
            return
        try:
            self.stop()
            time.sleep(0.3)
        finally:
            os._exit(0)


# ENTRYPOINT
def main():
    bot = GPTTeamTalkBot(os.environ.get("TT_CONFIG", "config.json"))

    def _sigterm(_signo, _frame):
        bot.log.info("Encerrando...")
        bot.stop()
        sys.exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _sigterm)
        except Exception:
            pass

    # autorestart se o loop principal morrer por exceção inesperada
    try:
        bot.connect_and_loop()
    except Exception as e:
        bot.log.exception("Loop principal morreu: %r", e)
        bot._graceful_restart()


if __name__ == "__main__":
    main()
