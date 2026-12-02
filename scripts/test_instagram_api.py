"""Diagnostico da Instagram Graph API para verificar o que o token consegue coletar.

Uso:
    1. Copie `.env.example` para `.env` e preencha `IG_ACCESS_TOKEN`.
    2. Execute: `python scripts/test_instagram_api.py`
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GRAPH_VERSION = "v21.0"
FACEBOOK_GRAPH_BASE = f"https://graph.facebook.com/{GRAPH_VERSION}"
INSTAGRAM_GRAPH_BASE = f"https://graph.instagram.com/{GRAPH_VERSION}"


def load_dotenv(env_path: Path) -> None:
    """Carrega variaveis de um arquivo .env simples para os.environ (sem sobrescrever)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def graph_get(base_url: str, endpoint: str, params: dict[str, str]) -> tuple[int, dict]:
    """Executa uma chamada GET na Graph API retornando (status_http, json_dict)."""
    query = urllib.parse.urlencode(params)
    url = f"{base_url}/{endpoint.lstrip('/')}?{query}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = {"raw_error": body}
        return exc.code, payload


def detect_ig_user_id(token: str) -> tuple[str | None, str]:
    """Tenta descobrir o IG User ID vinculado ao token e identifica o tipo de token."""
    status, me_data = graph_get(
        FACEBOOK_GRAPH_BASE,
        "me",
        {"fields": "id,name", "access_token": token},
    )
    if status == 200 and "id" in me_data:
        print(f"[OK] Token Facebook Graph valido para: {me_data.get('name')} (id={me_data.get('id')})")

        perm_status, perm_data = graph_get(
            FACEBOOK_GRAPH_BASE,
            "me/permissions",
            {"access_token": token},
        )
        if perm_status == 200:
            granted = [
                p["permission"]
                for p in perm_data.get("data", [])
                if p.get("status") == "granted"
            ]
            print(f"[INFO] Permissoes concedidas: {', '.join(granted) or 'nenhuma'}")

        acc_status, acc_data = graph_get(
            FACEBOOK_GRAPH_BASE,
            "me/accounts",
            {
                "fields": "id,name,instagram_business_account{id,username}",
                "access_token": token,
            },
        )
        if acc_status == 200:
            for page in acc_data.get("data", []):
                ig_acc = page.get("instagram_business_account")
                if ig_acc and ig_acc.get("id"):
                    print(
                        f"[OK] Pagina '{page.get('name')}' vinculada ao Instagram "
                        f"@{ig_acc.get('username', '?')} (ig_user_id={ig_acc['id']})"
                    )
                    return ig_acc["id"], "facebook"
            print("[AVISO] Nenhuma pagina com instagram_business_account encontrada em /me/accounts.")
        else:
            print(f"[AVISO] Falha em /me/accounts (HTTP {acc_status}): {acc_data}")
        return None, "facebook"

    # Tenta endpoint de Instagram Login (token IGAA...)
    ig_status, ig_me = graph_get(
        INSTAGRAM_GRAPH_BASE,
        "me",
        {"fields": "user_id,username,account_type", "access_token": token},
    )
    if ig_status == 200:
        print(
            f"[OK] Token Instagram Login detectado: @{ig_me.get('username')} "
            f"(type={ig_me.get('account_type')}, user_id={ig_me.get('user_id')})"
        )
        print(
            "[AVISO] Tokens de Instagram Login (graph.instagram.com) nao suportam "
            "business_discovery para contas de terceiros."
        )
        return ig_me.get("user_id"), "instagram_login"

    print(f"[ERRO] Nao foi possivel validar o token. Facebook HTTP {status}: {me_data}")
    return None, "unknown"


def test_business_discovery(token: str, ig_user_id: str, target_username: str) -> dict:
    """Testa coleta de perfil/posts e tenta leitura de comentarios via business_discovery."""
    results: dict = {"target_username": target_username}

    fields_posts = (
        f"business_discovery.username({target_username})"
        "{username,name,biography,followers_count,follows_count,media_count,"
        "media.limit(10){id,caption,media_type,timestamp,like_count,comments_count,permalink}}"
    )
    status_posts, data_posts = graph_get(
        FACEBOOK_GRAPH_BASE,
        ig_user_id,
        {"fields": fields_posts, "access_token": token},
    )
    results["profile_and_media_status"] = status_posts
    results["profile_and_media"] = data_posts

    if status_posts == 200 and "business_discovery" in data_posts:
        bd = data_posts["business_discovery"]
        media_list = bd.get("media", {}).get("data", [])
        print(
            f"[OK] business_discovery perfil @{bd.get('username')}: "
            f"{bd.get('followers_count')} seguidores, {bd.get('media_count')} posts "
            f"(amostra retornada: {len(media_list)} posts)"
        )
        if media_list:
            sample = media_list[0]
            print(
                f"     Post mais recente: id={sample.get('id')} | "
                f"data={sample.get('timestamp')} | likes={sample.get('like_count')} | "
                f"comments_count={sample.get('comments_count')}"
            )
    else:
        print(f"[ERRO] business_discovery falhou (HTTP {status_posts}): {data_posts}")
        return results

    # Teste 2: verificar se a API libera comentarios aninhados em conta de terceiro
    fields_comments = (
        f"business_discovery.username({target_username})"
        "{media.limit(2){id,comments_count,comments{id,text,timestamp,like_count,username}}}"
    )
    status_comments, data_comments = graph_get(
        FACEBOOK_GRAPH_BASE,
        ig_user_id,
        {"fields": fields_comments, "access_token": token},
    )
    results["nested_comments_status"] = status_comments
    results["nested_comments"] = data_comments
    if status_comments == 200:
        print("[SURPRESA/OK] Comentarios aninhados retornaram HTTP 200!")
    else:
        err = data_comments.get("error", {})
        print(
            f"[ESPERADO] Comentarios aninhados via business_discovery bloqueados "
            f"(HTTP {status_comments}, code={err.get('code')}): {err.get('message')}"
        )

    # Teste 3: tentar leitura direta em /{media_id}/comments no primeiro post
    media_list = data_posts["business_discovery"].get("media", {}).get("data", [])
    if media_list:
        first_media_id = media_list[0]["id"]
        st_direct, dt_direct = graph_get(
            FACEBOOK_GRAPH_BASE,
            f"{first_media_id}/comments",
            {"fields": "id,text,timestamp,like_count,username", "access_token": token},
        )
        results["direct_media_comments_status"] = st_direct
        results["direct_media_comments"] = dt_direct
        if st_direct == 200:
            print(f"[SURPRESA/OK] /{first_media_id}/comments retornou HTTP 200!")
        else:
            err = dt_direct.get("error", {})
            print(
                f"[ESPERADO] /{first_media_id}/comments bloqueado "
                f"(HTTP {st_direct}, code={err.get('code')}): {err.get('message')}"
            )

    return results


def main() -> int:
    root_dir = Path(__file__).resolve().parent.parent
    load_dotenv(root_dir / ".env")

    token = os.getenv("IG_ACCESS_TOKEN", "").strip()
    if not token:
        print(
            "ERRO: IG_ACCESS_TOKEN nao definido. "
            "Copie .env.example para .env e preencha IG_ACCESS_TOKEN.",
            file=sys.stderr,
        )
        return 1

    target = os.getenv("IG_TARGET_USERNAME", "huol_ufrn").strip() or "huol_ufrn"
    ig_user_id = os.getenv("IG_USER_ID", "").strip() or None

    if not ig_user_id:
        ig_user_id, token_type = detect_ig_user_id(token)
        if token_type == "instagram_login":
            return 2
        if not ig_user_id:
            print(
                "ERRO: Nao foi possivel descobrir IG_USER_ID automaticamente. "
                "Informe IG_USER_ID no .env se ja souber.",
                file=sys.stderr,
            )
            return 1
    else:
        print(f"[INFO] Usando IG_USER_ID do .env: {ig_user_id}")

    results = test_business_discovery(token, ig_user_id, target)

    out_dir = root_dir / "data" / "tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "instagram_api_test.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SALVO] Resultado completo salvo em: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
