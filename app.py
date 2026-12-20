import importlib.util
import io
import os
import re
import sys

# ------------------------------------------------------------------------------
# 0. KIỂM TRA ĐÃ CÀI ĐỦ THƯ VIỆN TỪ requirements.txt CHƯA (KHÔNG TỰ CÀI NGẦM)
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS_FILE = os.path.join(BASE_DIR, "requirements.txt")

REQUIRED_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "streamlit": "streamlit",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "openpyxl": "openpyxl",
    "plotly": "plotly",
}


def _require_installed_packages():
    missing = [
        pkg_name
        for mod_name, pkg_name in REQUIRED_MODULES.items()
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        raise SystemExit(
            "Chưa cài đủ thư viện từ requirements.txt (thiếu: "
            + ", ".join(missing)
            + ").\nHãy chạy lệnh sau trong terminal rồi chạy lại:\n"
            + f'  "{sys.executable}" -m pip install -r "{REQUIREMENTS_FILE}"'
        )


_require_installed_packages()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

st.set_page_config(
    page_title="IRT & Phân Cụm Chất Lượng Câu Hỏi",
    page_icon="📊",
    layout="wide",
)

# ------------------------------------------------------------------------------
# 1. DỮ LIỆU MẪU MẶC ĐỊNH (DÒNG 1 = HEADER, DÒNG 2 = KEY, DÒNG 3+ = BÀI LÀM)
# ------------------------------------------------------------------------------
SAMPLE_KEY_70 = ("ABCD" * 18)[:70]
rng_init = np.random.default_rng(42)
sample_lines = ["STT\tSBD\tMaDe\tBaiLam", f"0\t******\tde1\t{SAMPLE_KEY_70}"]
choices_4 = list("ABCD")

for i in range(1, 26):
    sbd = f"207{100 + i:03d}"
    theta_true = rng_init.normal(0.0, 1.1)
    chars = []
    for q_idx in range(70):
        b_true = np.sin(q_idx * 0.35) * 1.15
        a_true = 1.25 if q_idx % 7 != 0 else 0.45
        p_correct = expit(a_true * (theta_true - b_true))
        if rng_init.random() < 0.025:
            chars.append("*")
        elif rng_init.random() < p_correct:
            chars.append(SAMPLE_KEY_70[q_idx])
        else:
            wrong_pool = [c for c in choices_4 if c != SAMPLE_KEY_70[q_idx]]
            chars.append(rng_init.choice(wrong_pool))
    sample_lines.append(f"{i}\t{sbd}\tde1\t{''.join(chars)}")

DEFAULT_BAILAM_TXT = "\n".join(sample_lines)
DEFAULT_DETHI_Q_TXT = "stt\tde\tcauhoi\n1\tde1\t" + ";".join(str(k) for k in range(1, 71)) + "\n"


# ------------------------------------------------------------------------------
# 2. ĐỌC FILE: DÒNG 1 = HEADER, DÒNG 2 = KEY, DÒNG 3 TRỞ ĐI = BÀI LÀM THÍ SINH
# ------------------------------------------------------------------------------
def _detect_sep(txt: str) -> str:
    first_non_empty = next((ln for ln in txt.splitlines() if ln.strip()), "")
    if "\t" in first_non_empty:
        return "\t"
    if ";" in first_non_empty:
        return ";"
    if "," in first_non_empty and first_non_empty.count(",") >= 3:
        return ","
    return r"\s{2,}|\s+"


def _clean_seq(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return re.sub(r"\s+", "", str(val).strip()).upper()


def _read_excel_bytes(raw_bytes: bytes, fname: str) -> pd.DataFrame:
    if fname.endswith(".xls") and not fname.endswith(".xlsx"):
        try:
            return pd.read_excel(io.BytesIO(raw_bytes), header=None, dtype=str, engine="xlrd")
        except Exception:
            return pd.read_excel(io.BytesIO(raw_bytes), header=None, dtype=str)
    return pd.read_excel(io.BytesIO(raw_bytes), header=None, dtype=str, engine="openpyxl")


def prob_to_logit(p: float, eps: float = 1e-3) -> float:
    p_c = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p_c / (1.0 - p_c)))


def parse_exam_sheet_or_txt(uploaded_file, fallback_txt: str):
    if uploaded_file is None:
        txt = re.sub(r"[\u200b\ufeff\r]", "", fallback_txt)
        sep = _detect_sep(txt)
        raw_lines = [
            [p.strip() for p in re.split(sep, ln.strip()) if p.strip() != ""]
            for ln in txt.splitlines()
            if ln.strip()
        ]
    else:
        fname = uploaded_file.name.lower()
        raw_bytes = uploaded_file.getvalue()
        if fname.endswith((".xlsx", ".xls")):
            df_raw = _read_excel_bytes(raw_bytes, fname)
            df_raw = df_raw.dropna(how="all").reset_index(drop=True)
            raw_lines = [
                [str(v).strip() for v in row.tolist() if pd.notna(v) and str(v).strip() != ""]
                for _, row in df_raw.iterrows()
            ]
            raw_lines = [r for r in raw_lines if r]
        else:
            txt = re.sub(r"[\u200b\ufeff\r]", "", raw_bytes.decode("utf-8", errors="replace"))
            sep = _detect_sep(txt)
            raw_lines = [
                [p.strip() for p in re.split(sep, ln.strip()) if p.strip() != ""]
                for ln in txt.splitlines()
                if ln.strip()
            ]

    if len(raw_lines) < 3:
        raise ValueError(
            "File cần ít nhất 3 dòng: Dòng 1 (Header), Dòng 2 (Key đáp án), Dòng 3 trở đi (Bài làm thí sinh)."
        )

    first_tokens = [t.lower() for t in raw_lines[0]]
    has_header = any(
        t in {"stt", "sbd", "made", "ma_de", "bailam", "bai_lam", "dapan", "dap_an"}
        for t in first_tokens
    )
    data_start = 1 if has_header else 0

    if len(raw_lines) - data_start < 2:
        raise ValueError(
            "Sau dòng header cần có ít nhất 1 dòng key (dòng 2) và 1 dòng bài làm thí sinh (dòng 3)."
        )

    def _row_to_record(tokens: list[str], default_idx: int) -> dict:
        if len(tokens) >= 4:
            stt = tokens[0]
            sbd = tokens[1]
            made = tokens[2]
            bailam = _clean_seq("".join(tokens[3:]))
        elif len(tokens) == 3:
            stt = str(default_idx)
            sbd = tokens[0]
            made = tokens[1]
            bailam = _clean_seq(tokens[2])
        else:
            raise ValueError(f"Dòng dữ liệu thiếu cột: {tokens}")
        return {"STT": stt, "SBD": sbd, "MaDe": made, "BaiLam": bailam}

    key_rec = _row_to_record(raw_lines[data_start], 0)
    if not key_rec["BaiLam"]:
        raise ValueError("Dòng thứ 2 (dòng key) không có chuỗi đáp án hợp lệ.")

    key_map: dict[str, list[str]] = {
        "__ROW2_KEY__": list(key_rec["BaiLam"]),
    }
    if key_rec["MaDe"]:
        key_map[key_rec["MaDe"]] = list(key_rec["BaiLam"])

    student_rows = []
    for idx_r, tok in enumerate(raw_lines[data_start + 1 :], start=1):
        rec = _row_to_record(tok, idx_r)
        if re.fullmatch(r"\*+", rec["SBD"]):
            if rec["MaDe"] and rec["BaiLam"]:
                key_map[rec["MaDe"]] = list(rec["BaiLam"])
            continue
        student_rows.append(rec)

    df_students = pd.DataFrame(student_rows)
    if df_students.empty:
        raise ValueError("Không có dòng bài làm thí sinh nào từ dòng thứ 3 trở đi.")

    return df_students, key_map, key_rec


def parse_dethi_questions_txt(text: str) -> dict[str, list[str]]:
    lines = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {}

    q_by_exam: dict[str, list[str]] = {}
    current_exam = None

    for ln in lines:
        stripped = ln.strip()
        tokens = re.split(r"\t+|\s{2,}", stripped)
        if len(tokens) == 1 and re.fullmatch(r"\S+\s+\S+.*", stripped):
            parts_sp = stripped.split(None, 2)
            if len(parts_sp) >= 2 and parts_sp[0].isdigit():
                tokens = parts_sp

        low_set = {t.strip().lower() for t in tokens}
        if low_set.issubset({"stt", "de", "made", "ma_de", "cauhoi", "cau_hoi", "câu_hỏi"}):
            continue

        if len(tokens) >= 3 and re.search(r"[0-9A-Za-z].*[;,]", tokens[2]):
            exam_code = tokens[1].strip()
            q_ids = [x.strip() for x in re.split(r"[;,\s]+", tokens[2].strip()) if x.strip()]
            q_by_exam[exam_code] = q_ids
            current_exam = None
            continue

        if len(tokens) == 2 and tokens[0].isdigit():
            current_exam = tokens[1].strip()
            q_by_exam.setdefault(current_exam, [])
            continue

        if current_exam is not None and re.search(r"[0-9A-Za-z]", stripped):
            q_ids = [x.strip() for x in re.split(r"[;,\s]+", stripped) if x.strip()]
            q_by_exam[current_exam].extend(q_ids)

    return {k: v for k, v in q_by_exam.items() if len(v) > 0}


def _normalize_code(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).strip().lower())


def score_bailam(df_bailam: pd.DataFrame, ma_de: str, key_list: list[str], q_ids: list[str]):
    sub = df_bailam[df_bailam["MaDe"].astype(str).str.lower() == str(ma_de).strip().lower()].copy().reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"Không tìm thấy thí sinh nào thuộc mã đề '{ma_de}'.")

    n_q = len(key_list)
    q_cols = [f"Q{i+1} (ID:{q_ids[i]})" if i < len(q_ids) else f"Q{i+1}" for i in range(n_q)]
    ans_rows = []
    score_rows = []

    for _, row in sub.iterrows():
        s = str(row["BaiLam"]).upper()
        chars = list(s[:n_q]) + ["*"] * max(0, n_q - len(s))
        ans_rows.append(chars)
        sc = [
            0 if ch in {"*", "", " ", "NA", "NAN", "-"} else (1 if ch == k else 0)
            for ch, k in zip(chars, key_list)
        ]
        score_rows.append(sc)

    df_ans = pd.DataFrame(ans_rows, columns=q_cols)
    df_score = pd.DataFrame(score_rows, columns=q_cols)
    df_ans.insert(0, "SBD", sub["SBD"])
    df_ans.insert(1, "MaDe", sub["MaDe"])
    df_score.insert(0, "SBD", sub["SBD"])
    df_score.insert(1, "MaDe", sub["MaDe"])
    return df_ans, df_score, q_cols


# ------------------------------------------------------------------------------
# 3. ƯỚC LƯỢNG 2PL-IRT (MML VỚI GAUSS-HERMITE) & PHÂN CỤM CÂU HỎI
# ------------------------------------------------------------------------------
def fit_2pl_irt_v2(X: np.ndarray, n_quad: int = 21, l2_a: float = 0.25, l2_b: float = 0.05):
    X = np.asarray(X, dtype=float)
    n_persons, n_items = X.shape
    if n_persons == 0 or n_items == 0:
        raise ValueError("Ma trận điểm rỗng, không thể chạy 2PL-IRT.")

    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    theta_grid = np.sqrt(2.0) * gh_x
    weights = gh_w / np.sqrt(np.pi)
    weights = weights / np.sum(weights)

    a_init = np.ones(n_items)
    p_bar = np.clip(np.mean(X, axis=0), 0.05, 0.95)
    b_init = -np.log(p_bar / (1.0 - p_bar))
    params0 = np.concatenate([np.log(a_init), b_init])

    def neg_marginal_loglik(params):
        a_vec = np.clip(np.exp(params[:n_items]), 0.15, 4.5)
        b_vec = np.clip(params[n_items:], -5.0, 5.0)
        z_mat = (theta_grid[:, None] - b_vec[None, :]) * a_vec[None, :]
        p_mat = np.clip(expit(z_mat), 1e-7, 1.0 - 1e-7)
        lp_mat = np.log(p_mat)
        lq_mat = np.log(1.0 - p_mat)
        ll_ik = X @ lp_mat.T + (1.0 - X) @ lq_mat.T
        max_ll = np.max(ll_ik, axis=1, keepdims=True)
        marg_lik = np.sum(weights[None, :] * np.exp(ll_ik - max_ll), axis=1)
        log_marg = max_ll[:, 0] + np.log(np.maximum(marg_lik, 1e-300))
        reg = l2_a * np.sum((a_vec - 1.0) ** 2) + l2_b * np.sum(b_vec ** 2)
        return -np.sum(log_marg) + reg

    res = minimize(neg_marginal_loglik, params0, method="BFGS", options={"maxiter": 250})
    a_hat = np.clip(np.exp(res.x[:n_items]), 0.15, 4.5)
    b_hat = np.clip(res.x[n_items:], -5.0, 5.0)

    z_final = (theta_grid[:, None] - b_hat[None, :]) * a_hat[None, :]
    p_final = np.clip(expit(z_final), 1e-7, 1.0 - 1e-7)
    log_p_final = np.log(p_final)
    log_q_final = np.log(1.0 - p_final)
    ll_final = X @ log_p_final.T + (1.0 - X) @ log_q_final.T
    max_ll_final = np.max(ll_final, axis=1, keepdims=True)
    post = weights[None, :] * np.exp(ll_final - max_ll_final)
    post = post / np.sum(post, axis=1, keepdims=True)
    theta_eap = post @ theta_grid

    th_fine = np.linspace(-3.5, 3.5, 141)
    z_f = (th_fine[:, None] - b_hat[None, :]) * a_hat[None, :]
    p_f = expit(z_f)
    tif = np.sum((a_hat[None, :] ** 2) * p_f * (1.0 - p_f), axis=1)
    sem_th = 1.0 / np.sqrt(np.maximum(tif, 1e-6))

    return {
        "a": a_hat,
        "b": b_hat,
        "theta_eap": theta_eap,
        "th_fine": th_fine,
        "tif": tif,
        "sem_th": sem_th,
    }


@st.cache_data(show_spinner=False)
def run_irt_cached(X_bytes: bytes, shape: tuple[int, int]):
    X_arr = np.frombuffer(X_bytes, dtype=np.float64).reshape(shape)
    return fit_2pl_irt_v2(X_arr)


def _classify_single_item(p_val: float, r_pbis: float, a_val: float, b_val: float) -> tuple[str, str]:
    if a_val >= 0.90 and r_pbis >= 0.20 and -2.20 <= b_val <= 2.20:
        return (
            "Câu ổn định - phân biệt tốt",
            "Giữ nguyên trong ngân hàng đề; có thể dùng làm câu chuẩn tham chiếu.",
        )
    if b_val > 1.30 or p_val < 0.35:
        return (
            "Cần sửa: Độ khó cao / lệch chuẩn",
            "Rà soát lại độ khó kiến thức, phương án gây nhiễu quá gắt hoặc kiểm tra lại key đáp án.",
        )
    if p_val > 0.88 and a_val < 0.85:
        return (
            "Cần sửa: Dễ / phân biệt yếu",
            "Cân nhắc nâng độ phân biệt bằng cách làm rõ phương án nhiễu hoặc chỉ giữ làm câu khởi động.",
        )
    return (
        "Cần sửa: Phân biệt kém / cần rà soát",
        "Kiểm tra lại tính rõ ràng của câu hỏi, độ phân biệt với nhóm năng lực cao-thấp và các phương án nhiễu.",
    )


def _name_cluster_irt(a_mean: float, b_mean: float) -> str:
    if b_mean > 2.5 and a_mean < 0.6:
        return "Ngoại lai rất khó / Phân biệt thấp (Kiểm tra gấp)"
    if a_mean < 0.65 and b_mean <= 2.5:
        return "Phân biệt thấp / Nhiễu (Rà soát hoặc loại bỏ)"
    if a_mean >= 1.0 and -1.5 <= b_mean <= 1.5:
        return "Câu hỏi Chuẩn (Phân biệt tốt, độ khó cân bằng)"
    if a_mean >= 1.0 and b_mean < -1.5:
        return "Phân biệt tốt nhưng Dễ (Dùng làm câu nền tảng / Cân đối)"
    if a_mean >= 1.0 and b_mean > 1.5:
        return "Phân biệt tốt nhưng Khó (Dùng phân hóa nhóm khá/giỏi)"
    if b_mean < -2.5:
        return "Rất dễ / Phân biệt trung bình-yếu (Cân nhắc tinh gọn)"
    return "Trung bình / Lệch tham số (Cần theo dõi thêm)"


def evaluate_items_and_cluster(
    q_cols: list[str],
    q_ids: list[str],
    df_score: pd.DataFrame,
    key_list: list[str],
    irt_res: dict,
    min_cluster_size: int = 3,
    seed: int = 42,
):
    X = df_score[q_cols].values.astype(float)
    total_sc = np.sum(X, axis=1)

    rows = []
    for idx, q in enumerate(q_cols):
        col = X[:, idx]
        p_val = float(np.mean(col))
        logit_p = prob_to_logit(p_val)
        r_pbis = float(np.corrcoef(col, total_sc)[0, 1]) if (np.std(col) > 0 and np.std(total_sc) > 0) else 0.0
        if np.isnan(r_pbis):
            r_pbis = 0.0
        a_v = float(irt_res["a"][idx])
        b_v = float(irt_res["b"][idx])
        label_q, rec_q = _classify_single_item(p_val, r_pbis, a_v, b_v)

        rows.append({
            "CauTrongDe": f"Q{idx+1}",
            "ID_CauHoi": q_ids[idx] if idx < len(q_ids) else str(idx + 1),
            "DapAnDung": key_list[idx],
            "TyLeDung_p": round(p_val, 3),
            "Logit_p": round(logit_p, 3),
            "r_pbis": round(r_pbis, 3),
            "IRT_a": round(a_v, 3),
            "IRT_b": round(b_v, 3),
            "DanhGiaChatLuong": label_q,
            "KhuyenNghi": rec_q,
        })

    df_items = pd.DataFrame(rows)

    irt_cluster_cols = ["IRT_a", "IRT_b"]
    X_raw = np.nan_to_num(df_items[irt_cluster_cols].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)

    if len(df_items) < 3 or np.allclose(X_raw, 0.0):
        df_items["Cum"] = 0
        df_items["NhomPhanCum"] = "Nhóm 1: Mặc định (Dữ liệu ít hoặc đồng nhất)"
        return df_items, 1, 0.0

    X_scaled = StandardScaler().fit_transform(X_raw)
    max_k = min(6, len(df_items) - 1)
    k_candidates = list(range(2, max_k + 1))

    best_k = k_candidates[0]
    best_sil = -1.0
    eligible_found = False

    for k in k_candidates:
        labels_tmp = KMeans(n_clusters=k, n_init=50, random_state=seed).fit_predict(X_scaled)
        n_unique = len(set(labels_tmp))
        if n_unique <= 1:
            continue
        min_sz = int(pd.Series(labels_tmp).value_counts().min())
        sil = float(silhouette_score(X_scaled, labels_tmp))

        if min_sz >= min_cluster_size:
            if not eligible_found or sil > best_sil:
                eligible_found = True
                best_sil = sil
                best_k = k
        elif not eligible_found and sil > best_sil:
            best_sil = sil
            best_k = k

    if best_sil < 0:
        best_sil = 0.0

    clusters = KMeans(n_clusters=best_k, n_init=50, random_state=seed).fit_predict(X_scaled)
    df_items["Cum"] = clusters

    cluster_means = (
        df_items.groupby("Cum")[irt_cluster_cols]
        .mean()
        .sort_values(by=["IRT_a", "IRT_b"], ascending=[False, True])
    )

    used_names: dict[str, int] = {}
    label_mapping: dict[int, str] = {}
    for idx_c, (cid, r_mean) in enumerate(cluster_means.iterrows()):
        base_name = _name_cluster_irt(float(r_mean["IRT_a"]), float(r_mean["IRT_b"]))
        if base_name in used_names:
            used_names[base_name] += 1
            final_name = (
                f"{base_name} [Biến thể {used_names[base_name]}: "
                f"a={r_mean['IRT_a']:.2f}, b={r_mean['IRT_b']:.2f}]"
            )
        else:
            used_names[base_name] = 1
            final_name = base_name
        label_mapping[int(cid)] = f"Nhóm {idx_c + 1}: {final_name}"

    df_items["NhomPhanCum"] = df_items["Cum"].map(label_mapping)
    return df_items, best_k, best_sil


def build_student_report(df_score: pd.DataFrame, q_cols: list[str], irt_res: dict):
    n_q = max(len(q_cols), 1)
    correct_cnt = df_score[q_cols].sum(axis=1).values
    prop_correct = correct_cnt / n_q
    score_10 = np.round(prop_correct * 10.0, 2)
    logit_scores = np.round([prob_to_logit(float(p)) for p in prop_correct], 2)
    theta = np.round(irt_res["theta_eap"], 2)

    levels = [
        "Cao" if th >= 1.0 else ("Trung bình - Khá" if th >= -0.5 else "Cần hỗ trợ thêm")
        for th in theta
    ]
    return pd.DataFrame({
        "SBD": df_score["SBD"],
        "MaDe": df_score["MaDe"],
        "SoCauDung": correct_cnt,
        "TongCau": len(q_cols),
        "Diem_10": score_10,
        "Logit_Diem": logit_scores,
        "NangLuc_theta": theta,
        "MucNangLuc": levels,
    })


# ------------------------------------------------------------------------------
# 4. GIAO DIỆN WEB STREAMLIT HOÀN CHỈNH
# ------------------------------------------------------------------------------
st.title("📊 Hệ Thống Phân Tích IRT & Kiểm Tra Chất Lượng Câu Hỏi")
st.caption("Quy ước: Dòng 1 = Header | Dòng 2 = Key đáp án | Từ dòng 3 trở đi = Bài làm thí sinh | Bấm vào nút tròn tương quan Logit_p vs b để xem câu hỏi.")

with st.sidebar:
    st.header("1. Import Dữ Liệu")
    up_main = st.file_uploader("① File dữ liệu (Dòng 2 = Key, Dòng 3+ = Bài làm)", type=["xlsx", "xls", "csv", "txt"])
    up_dethi_q = st.file_uploader("② File cấu trúc câu hỏi theo đề (.txt - tùy chọn)", type=["txt"])

    dethi_q_text = up_dethi_q.getvalue().decode("utf-8", errors="replace") if up_dethi_q else DEFAULT_DETHI_Q_TXT
    df_students_all, key_map, key_rec = parse_exam_sheet_or_txt(up_main, DEFAULT_BAILAM_TXT)
    exam_q_map = parse_dethi_questions_txt(dethi_q_text)

    st.success(f"Key dòng 2: Mã đề `{key_rec['MaDe']}` ({len(key_rec['BaiLam'])} câu) | Thí sinh: {len(df_students_all)} dòng")

    made_list = sorted(df_students_all["MaDe"].dropna().unique().tolist())
    if not made_list:
        st.error("Không tìm thấy mã đề nào trong dữ liệu bài làm.")
        st.stop()
    selected_made = st.selectbox("Chọn Mã Đề bài làm", options=made_list)

    available_keys = [k for k in key_map.keys() if k != "__ROW2_KEY__"] + ["__ROW2_KEY__"]
    default_k = key_rec["MaDe"] if _normalize_code(key_rec["MaDe"]) == _normalize_code(selected_made) else "__ROW2_KEY__"
    selected_key_name = st.selectbox(
        "Nguồn Key sử dụng",
        options=available_keys,
        index=available_keys.index(default_k) if default_k in available_keys else 0,
    )

    run_btn = st.button("🚀 Phân tích", type="primary", use_container_width=True)

if "irt_payload" not in st.session_state:
    st.session_state["irt_payload"] = None

config_signature = (
    getattr(up_main, "name", None),
    getattr(up_main, "size", None),
    getattr(up_dethi_q, "name", None),
    getattr(up_dethi_q, "size", None),
    selected_made,
    selected_key_name,
)

should_run = (
    run_btn
    or (st.session_state["irt_payload"] is None)
    or (st.session_state.get("config_signature") != config_signature)
)

if should_run:
    try:
        with st.spinner("Đang chấm điểm, tính Logit, ước lượng 2PL-IRT và phân cụm câu hỏi..."):
            raw_key_list = key_map[selected_key_name]
            matched_q_ids = None
            for k_ex, ids_ex in exam_q_map.items():
                if _normalize_code(k_ex) == _normalize_code(selected_made):
                    matched_q_ids = ids_ex
                    break

            n_q_final = len(raw_key_list)
            if matched_q_ids:
                n_q_final = min(n_q_final, len(matched_q_ids))
            if n_q_final <= 0:
                raise ValueError("Không xác định được số câu hỏi hợp lệ từ key.")

            key_list = raw_key_list[:n_q_final]
            q_ids_final = matched_q_ids[:n_q_final] if matched_q_ids else [str(i + 1) for i in range(n_q_final)]

            df_ans, df_score, q_cols = score_bailam(df_students_all, selected_made, key_list, q_ids_final)
            X_mat = np.ascontiguousarray(df_score[q_cols].values, dtype=np.float64)
            irt_res = run_irt_cached(X_mat.tobytes(), X_mat.shape)
            df_items, best_k, best_sil = evaluate_items_and_cluster(q_cols, q_ids_final, df_score, key_list, irt_res)
            df_students = build_student_report(df_score, q_cols, irt_res)

            st.session_state["config_signature"] = config_signature
            st.session_state["irt_payload"] = {
                "n_q_final": n_q_final,
                "key_list": key_list,
                "q_ids_final": q_ids_final,
                "q_cols": q_cols,
                "df_ans": df_ans,
                "df_score": df_score,
                "irt_res": irt_res,
                "df_items": df_items,
                "best_k": best_k,
                "best_sil": best_sil,
                "df_students": df_students,
            }
    except Exception as e:
        st.error(f"Lỗi xử lý dữ liệu: {e}")
        st.stop()

payload = st.session_state["irt_payload"]
n_q_final = payload["n_q_final"]
key_list = payload["key_list"]
q_ids_final = payload["q_ids_final"]
q_cols = payload["q_cols"]
df_ans = payload["df_ans"]
df_score = payload["df_score"]
irt_res = payload["irt_res"]
df_items = payload["df_items"]
best_k = payload["best_k"]
best_sil = payload["best_sil"]
df_students = payload["df_students"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Số thí sinh", len(df_students))
c2.metric("Số câu hỏi", n_q_final)
c3.metric("Điểm TB (thang 10)", f"{df_students['Diem_10'].mean():.2f}")
c4.metric("Logit TB / θ TB", f"{df_students['Logit_Diem'].mean():.2f} / {df_students['NangLuc_theta'].mean():.2f}")

tab1, tab2, tab3 = st.tabs([
    "🧑‍🎓 Báo Cáo Từng Thí Sinh & Chi Tiết TL - ĐA",
    "📈 Phân Bố Năng Lực, Logit & Độ Chính Xác IRT",
    "🧩 Kiểm Tra, Phân Cụm & Tổng Kết Câu Cần Sửa",
])

with tab1:
    st.subheader("Bảng báo cáo điểm, thang đo Logit & năng lực thí sinh")
    st.dataframe(df_students, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Xem chi tiết từng câu hỏi: Trả lời (TL) vs Đáp án đúng (ĐA)")
    student_labels = [
        f"{r['SBD']} | Điểm: {r['Diem_10']} | Logit: {r['Logit_Diem']} | θ: {r['NangLuc_theta']} ({r['MucNangLuc']})"
        for _, r in df_students.iterrows()
    ]
    sel_label = st.selectbox("Chọn thí sinh để xem chi tiết:", options=student_labels)
    sel_idx = student_labels.index(sel_label)
    only_wrong = st.checkbox("Chỉ lọc các câu làm SAI hoặc BỎ TRỐNG (*)", value=False)

    detail_rows = []
    for idx_q, q in enumerate(q_cols):
        tl_val = df_ans.loc[sel_idx, q]
        da_val = key_list[idx_q]
        sc_val = int(df_score.loc[sel_idx, q])
        if tl_val == "*":
            status = "Bỏ trống (*)"
        elif sc_val == 1:
            status = "Đúng"
        else:
            status = "Sai"

        if only_wrong and status == "Đúng":
            continue

        detail_rows.append({
            "Câu": f"Q{idx_q+1}",
            "ID Câu hỏi": q_ids_final[idx_q],
            "TL (Thí sinh)": tl_val,
            "ĐA (Đáp án)": da_val,
            "Trạng thái": status,
            "Logit câu p": df_items.loc[idx_q, "Logit_p"],
            "Độ khó b": df_items.loc[idx_q, "IRT_b"],
            "Phân biệt a": df_items.loc[idx_q, "IRT_a"],
            "Đánh giá": df_items.loc[idx_q, "DanhGiaChatLuong"],
        })

    st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Xuất báo cáo CSV")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "⬇️ Tải bảng điểm & năng lực thí sinh (.csv)",
            data=df_students.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"bao_cao_thi_sinh_{selected_made}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_dl2:
        st.download_button(
            "⬇️ Tải bảng đánh giá & phân cụm câu hỏi (.csv)",
            data=df_items.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"danh_gia_cau_hoi_{selected_made}.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab2:
    st.subheader("Năng lực thí sinh (θ) và Độ khó câu hỏi (b) trên cùng thang đo")
    theta_arr = np.asarray(df_students["NangLuc_theta"], dtype=float)
    b_arr = np.clip(np.asarray(df_items["IRT_b"], dtype=float), -4.0, 4.0)
    mean_theta = float(np.mean(theta_arr))
    med_b = float(np.median(b_arr))

    fig_wb, ax_wb = plt.subplots(figsize=(8.2, 4.5))
    x_grid = np.linspace(-4.5, 4.5, 300)

    if len(theta_arr) >= 2 and np.std(theta_arr) > 1e-6:
        kde_th = gaussian_kde(theta_arr)(x_grid)
        ax_wb.plot(x_grid, kde_th, color="#2563eb", lw=1.6, label="Năng lực thí sinh (θ_EAP)")
        ax_wb.fill_between(x_grid, kde_th, color="#2563eb", alpha=0.25)

    if len(b_arr) >= 2 and np.std(b_arr) > 1e-6:
        kde_b = gaussian_kde(b_arr)(x_grid)
        ax_wb.plot(x_grid, kde_b, color="#f97316", lw=1.6, linestyle="--", label="Độ khó câu hỏi (b, clip [-4, 4])")
        ax_wb.fill_between(x_grid, kde_b, color="#f97316", alpha=0.22)

    ax_wb.axvline(mean_theta, color="#1d4ed8", linestyle=":", lw=1.8, label=f"TB θ = {mean_theta:.2f}")
    ax_wb.axvline(med_b, color="#f59e0b", linestyle=":", lw=1.8, label=f"Trung vị b = {med_b:.2f}")

    ax_wb.set_xlim(-4.5, 4.5)
    ax_wb.set_ylim(bottom=0)
    ax_wb.set_title("Năng lực thí sinh (θ) và Độ khó câu hỏi (b) trên cùng thang đo")
    ax_wb.set_xlabel("Thang đo chuẩn hóa (Logit)")
    ax_wb.set_ylabel("Density")
    ax_wb.grid(True, alpha=0.35)
    ax_wb.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig_wb)

    st.divider()
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
        ax1.hist(df_students["NangLuc_theta"], bins=min(15, max(5, len(df_students))), color="#2563eb", alpha=0.85, edgecolor="white")
        ax1.axvline(df_students["NangLuc_theta"].mean(), color="#dc2626", linestyle="--", label=f"TB θ = {df_students['NangLuc_theta'].mean():.2f}")
        ax1.set_title("Phân bố năng lực thí sinh (θ)")
        ax1.set_xlabel("Năng lực (θ)")
        ax1.set_ylabel("Số thí sinh")
        ax1.legend()
        st.pyplot(fig1)

    with col_g2:
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
        th_f = irt_res["th_fine"]
        ax2.plot(th_f, irt_res["tif"], color="#059669", lw=2, label="TIF")
        ax2.set_xlabel("Năng lực (θ)")
        ax2.set_ylabel("Thông tin TIF", color="#059669")
        ax2_twin = ax2.twinx()
        ax2_twin.plot(th_f, irt_res["sem_th"], color="#d97706", lw=2, linestyle="--", label="SEM(θ)")
        ax2_twin.set_ylabel("Sai số chuẩn SEM(θ)", color="#d97706")
        ax2.set_title("Độ thông tin đề thi (TIF) & Sai số chuẩn SEM(θ)")
        st.pyplot(fig2)

    st.divider()
    st.subheader("Thang đo Logit của câu hỏi (Logit_p) & tương quan độ khó IRT (b)")
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        fig_l1, ax_l1 = plt.subplots(figsize=(6.5, 4.2))
        ax_l1.hist(df_items["Logit_p"], bins=min(15, max(5, len(df_items))), color="#0f766e", alpha=0.85, edgecolor="white")
        ax_l1.axvline(df_items["Logit_p"].mean(), color="#dc2626", linestyle="--", label=f"TB Logit_p = {df_items['Logit_p'].mean():.2f}")
        ax_l1.set_title("Phân bố thang đo Logit của câu hỏi (ln[p/(1-p)])")
        ax_l1.set_xlabel("Logit_p")
        ax_l1.set_ylabel("Số câu hỏi")
        ax_l1.legend()
        st.pyplot(fig_l1)

    with col_l2:
        st.caption("Bấm vào từng nút tròn trên biểu đồ để xem câu hỏi số mấy và thông số chi tiết.")
        if HAS_PLOTLY:
            custom_data_mat = np.column_stack([
                df_items["CauTrongDe"].values,
                df_items["ID_CauHoi"].values,
                df_items["TyLeDung_p"].values,
                df_items["IRT_a"].values,
                df_items["r_pbis"].values,
                df_items["DanhGiaChatLuong"].values,
            ])
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=df_items["Logit_p"],
                y=df_items["IRT_b"],
                mode="markers",
                name="Câu hỏi",
                customdata=custom_data_mat,
                marker=dict(
                    size=10,
                    color="#2563eb",
                    opacity=0.82,
                    line=dict(width=1, color="#1e3a8a"),
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (ID: %{customdata[1]})<br>"
                    "Logit_p: %{x:.3f} | Độ khó b: %{y:.3f}<br>"
                    "Tỷ lệ đúng p: %{customdata[2]:.3f} | Phân biệt a: %{customdata[3]:.3f}<br>"
                    "r_pbis: %{customdata[4]:.3f}<br>"
                    "Đánh giá: %{customdata[5]}<extra></extra>"
                ),
            ))
            fig_sc.update_layout(
                title="Tương quan giữa Logit_p và Độ khó IRT (b) (Bấm vào nút tròn)",
                xaxis_title="Logit_p",
                yaxis_title="Độ khó IRT (b)",
                height=390,
                margin=dict(l=45, r=20, t=45, b=45),
                plot_bgcolor="white",
                paper_bgcolor="white",
            )
            fig_sc.update_xaxes(showgrid=True, gridcolor="#e5e7eb", zeroline=True, zerolinecolor="#cbd5e1")
            fig_sc.update_yaxes(showgrid=True, gridcolor="#e5e7eb", zeroline=True, zerolinecolor="#cbd5e1")

            try:
                ev = st.plotly_chart(
                    fig_sc,
                    use_container_width=True,
                    on_select="rerun",
                    selection_mode="points",
                    key="logit_b_scatter_click",
                )
                selected_indices = []
                if ev and getattr(ev, "selection", None):
                    pts = ev.selection.get("points", []) if isinstance(ev.selection, dict) else getattr(ev.selection, "points", [])
                    for p_item in pts:
                        p_idx = p_item.get("point_index") if isinstance(p_item, dict) else getattr(p_item, "point_index", None)
                        if p_idx is not None and 0 <= int(p_idx) < len(df_items):
                            selected_indices.append(int(p_idx))
                selected_indices = list(dict.fromkeys(selected_indices))

                if selected_indices:
                    picked_q_str = ", ".join(
                        f"{df_items.loc[i, 'CauTrongDe']} (ID: {df_items.loc[i, 'ID_CauHoi']})"
                        for i in selected_indices
                    )
                    st.success(f"📌 Đã chọn: **{picked_q_str}**")
                    st.dataframe(
                        df_items.iloc[selected_indices][[
                            "CauTrongDe", "ID_CauHoi", "DapAnDung", "TyLeDung_p",
                            "Logit_p", "IRT_b", "IRT_a", "r_pbis", "DanhGiaChatLuong", "KhuyenNghi"
                        ]],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("Chưa chọn nút tròn nào — hãy bấm trực tiếp lên một chấm tròn trên biểu đồ.")
            except TypeError:
                st.plotly_chart(fig_sc, use_container_width=True)
                q_pick_opts = [
                    f"{r['CauTrongDe']} (ID:{r['ID_CauHoi']}) | Logit_p={r['Logit_p']} | b={r['IRT_b']}"
                    for _, r in df_items.iterrows()
                ]
                q_sel = st.selectbox("Chọn câu hỏi để xem thông số:", options=q_pick_opts)
                q_i = q_pick_opts.index(q_sel)
                st.info(f"📌 Đang xem: **{df_items.loc[q_i, 'CauTrongDe']}** (ID: `{df_items.loc[q_i, 'ID_CauHoi']}`)")
                st.dataframe(df_items.iloc[[q_i]], width="stretch", hide_index=True)
        else:
            fig_sc_fb, ax_sc_fb = plt.subplots(figsize=(6.5, 4.2))
            ax_sc_fb.scatter(df_items["Logit_p"], df_items["IRT_b"], s=45, alpha=0.8, color="#2563eb")
            ax_sc_fb.set_title("Tương quan giữa Logit_p và Độ khó IRT (b)")
            ax_sc_fb.set_xlabel("Logit_p")
            ax_sc_fb.set_ylabel("Độ khó IRT (b)")
            st.pyplot(fig_sc_fb)
            q_pick_opts = [
                f"{r['CauTrongDe']} (ID:{r['ID_CauHoi']}) | Logit_p={r['Logit_p']} | b={r['IRT_b']}"
                for _, r in df_items.iterrows()
            ]
            q_sel = st.selectbox("Chọn câu hỏi để xem thông số:", options=q_pick_opts)
            q_i = q_pick_opts.index(q_sel)
            st.info(f"📌 Đang xem: **{df_items.loc[q_i, 'CauTrongDe']}** (ID: `{df_items.loc[q_i, 'ID_CauHoi']}`)")
            st.dataframe(df_items.iloc[[q_i]], width="stretch", hide_index=True)

with tab3:
    st.subheader("Tổng kết câu ổn định & danh sách các câu cần sửa")
    st.caption(f"Phân cụm K-Means tham khảo: K = {best_k} (Silhouette = {best_sil:.2f}). Danh sách dưới đây nhóm theo chất lượng câu hỏi.")

    def _fmt_q_item(row_s) -> str:
        return (
            f"**{row_s['CauTrongDe']}** (ID: `{row_s['ID_CauHoi']}`, p={row_s['TyLeDung_p']:.2f}, "
            f"Logit={row_s['Logit_p']:.2f}, a={row_s['IRT_a']:.2f}, b={row_s['IRT_b']:.2f})"
        )

    stable_df = df_items[df_items["DanhGiaChatLuong"] == "Câu ổn định - phân biệt tốt"]
    fix_groups = [
        grp_name
        for grp_name in df_items["DanhGiaChatLuong"].unique()
        if grp_name != "Câu ổn định - phân biệt tốt"
    ]

    col_sum1, col_sum2 = st.columns(2)
    with col_sum1:
        st.markdown(f"### ✅ Câu ổn định - phân biệt tốt ({len(stable_df)} câu)")
        if stable_df.empty:
            st.info("Chưa có câu nào đạt ngưỡng ổn định - phân biệt tốt theo tiêu chí hiện tại.")
        else:
            rec_stable = stable_df["KhuyenNghi"].iloc[0]
            st.caption(f"Hướng xử lý: {rec_stable}")
            for _, r_st in stable_df.iterrows():
                st.markdown(f"* {_fmt_q_item(r_st)}")

    with col_sum2:
        total_fix = int(len(df_items) - len(stable_df))
        st.markdown(f"### 🛠️ Tổng kết các câu cần sửa ({total_fix} câu)")
        if total_fix == 0:
            st.success("Tất cả các câu hỏi đều nằm trong nhóm ổn định - phân biệt tốt.")
        else:
            for g_name in fix_groups:
                sub_g = df_items[df_items["DanhGiaChatLuong"] == g_name]
                g_rec = sub_g["KhuyenNghi"].iloc[0]
                st.markdown(f"**{g_name} ({len(sub_g)} câu)** — *Khuyến nghị:* {g_rec}")
                for _, r_g in sub_g.iterrows():
                    st.markdown(f"  * {_fmt_q_item(r_g)}")

    st.divider()
    st.subheader("Bảng chi tiết thông số & phân cụm từng câu hỏi")
    st.dataframe(df_items, width="stretch", hide_index=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig3, ax3 = plt.subplots(figsize=(6.5, 4.3))
        for grp, gdf in df_items.groupby("DanhGiaChatLuong"):
            ax3.scatter(gdf["IRT_b"], gdf["IRT_a"], s=65, alpha=0.85, label=grp)
        ax3.set_title("Phân cụm câu hỏi theo Độ khó (b) & Độ phân biệt (a)")
        ax3.set_xlabel("Độ khó IRT (b)")
        ax3.set_ylabel("Độ phân biệt IRT (a)")
        ax3.legend(fontsize=8)
        st.pyplot(fig3)

    with col_c2:
        fig4, ax4 = plt.subplots(figsize=(6.5, 4.3))
        th_f = irt_res["th_fine"]
        candidates = [
            (df_items["IRT_a"].idxmax(), "Phân biệt cao nhất", "#2563eb"),
            (df_items["IRT_b"].idxmax(), "Độ khó cao nhất", "#dc2626"),
            (df_items["IRT_a"].idxmin(), "Phân biệt thấp nhất", "#7c3aed"),
        ]
        for idx_c, tag, color_c in candidates:
            a_v = df_items.loc[idx_c, "IRT_a"]
            b_v = df_items.loc[idx_c, "IRT_b"]
            q_lbl = f"{df_items.loc[idx_c, 'CauTrongDe']} (ID:{df_items.loc[idx_c, 'ID_CauHoi']})"
            ax4.plot(th_f, expit(a_v * (th_f - b_v)), lw=2, color=color_c, label=f"{q_lbl} - {tag}")
        ax4.set_title("Đường đặc trưng câu hỏi tiêu biểu (ICC)")
        ax4.set_xlabel("Năng lực (θ)")
        ax4.set_ylabel("Xác suất đúng P(θ)")
        ax4.set_ylim(-0.05, 1.05)
        ax4.legend(fontsize=8)
        st.pyplot(fig4)