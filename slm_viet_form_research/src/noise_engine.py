"""
Bộ tạo nhiễu tiếng Việt thực tế (Vietnamese Noise Engine) gồm 3 cấp độ:
  - clean: Văn bản tiếng Việt chuẩn có dấu
  - no_accent: Mất dấu tiếng Việt 100%
  - chat_noisy: Kết hợp từ viết tắt kiểu chat/SMS thực tế + mất dấu tiếng Việt

Đồng thời cài đặt bộ Khôi phục dấu & Từ viết tắt thống kê (Statistical Bigram + Lexicon Restorer)
học hoàn toàn từ tập Train của PhoATIS để làm mô hình tiền xử lý cho Baseline Cascade (Restorer -> JointIDSF).
"""
from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter, defaultdict


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def count_accented_chars(text: str) -> int:
    count = 0
    for ch in text:
        if ch in ("đ", "Đ"):
            count += 1
        else:
            nfkd = unicodedata.normalize("NFKD", ch)
            if any(unicodedata.combining(c) for c in nfkd):
                count += 1
    return count


# Từ điển viết tắt kiểu chat/tin nhắn tiếng Việt thực tế (sắp xếp cụm dài trước để ưu tiên khớp cụm dài)
CHAT_ABBREV_RULES: list[tuple[str, list[str]]] = [
    ("thành phố hồ chí minh", ["sg", "tphcm", "hcm"]),
    ("sân bay tân sơn nhất", ["sb tsn", "tsn"]),
    ("sân bay quốc tế nội bài", ["sb noi bai", "sb nb"]),
    ("sân bay nội bài", ["sb nb", "sb noi bai"]),
    ("tân sơn nhất", ["tsn"]),
    ("nội bài", ["nb"]),
    ("buôn ma thuột", ["bmt"]),
    ("thành phố vinh", ["tp vinh"]),
    ("hãng hàng không vietnam airlines", ["hang vna", "vna"]),
    ("vietnam airlines", ["vna"]),
    ("vietjet air", ["vj"]),
    ("hãng hàng không", ["hang"]),
    ("hà nội", ["hn"]),
    ("đà nẵng", ["dn"]),
    ("hải phòng", ["hp"]),
    ("nha trang", ["nt"]),
    ("đà lạt", ["dl"]),
    ("cần thơ", ["ct"]),
    ("phú quốc", ["pq"]),
    ("hạ long", ["hl"]),
    ("quy nhơn", ["qn"]),
    ("thanh hóa", ["th"]),
    ("khứ hồi", ["2 chieu", "khu hoi"]),
    ("một chiều", ["1 chieu"]),
    ("hạng thương gia", ["hang tg", "thuong gia"]),
    ("hạng phổ thông", ["hang pt", "pho thong"]),
    ("hạng nhất", ["hang 1", "hang nhat"]),
    ("thứ hai", ["t2"]),
    ("thứ ba", ["t3"]),
    ("thứ tư", ["t4"]),
    ("thứ năm", ["t5"]),
    ("thứ sáu", ["t6"]),
    ("thứ bảy", ["t7"]),
    ("chủ nhật", ["cn"]),
    ("buổi sáng", ["sang"]),
    ("buổi chiều", ["chieu"]),
    ("buổi tối", ["toi"]),
    ("chuyến bay", ["cb", "chuyen bay"]),
    ("sân bay", ["sb"]),
    ("thành phố", ["tp"]),
    ("bao nhiêu", ["bn"]),
    ("không", ["ko", "k"]),
    ("được", ["dc"]),
    ("trước", ["trc"]),
    ("những", ["nhg"]),
    ("với", ["vs"]),
    # Mở rộng cho miền y tế / hành chính (PhoNER Zero-shot)
    ("trung tâm kiểm soát bệnh tật", ["cdc", "ttksbt"]),
    ("bệnh nhân", ["bn"]),
    ("bệnh viện", ["bv"]),
    ("triệu chứng", ["tc"]),
    ("phường", ["p."]),
    ("quận", ["q."]),
    ("dương tính", ["+ tinh", "duong tinh"]),
    ("âm tính", ["am tinh"]),
    ("cách ly", ["cl", "cach ly"]),
]


def make_chat_noisy(text: str, rng: random.Random, abbrev_prob: float = 0.85) -> tuple[str, int]:
    """
    Biến đổi câu tiếng Việt sạch sang câu chat nhiễu:
      1. Áp dụng từ viết tắt kiểu chat tiếng Việt với xác suất abbrev_prob
      2. Loại bỏ toàn bộ dấu tiếng Việt và chuẩn hóa khoảng trắng
    Trả về (câu_nhiễu, số_lần_viết_tắt_đã_áp_dụng).
    """
    lowered = text.lower()
    applied = 0
    for phrase, candidates in CHAT_ABBREV_RULES:
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        matches = list(re.finditer(pattern, lowered))
        if not matches:
            continue
        for m in reversed(matches):
            if rng.random() <= abbrev_prob:
                rep = rng.choice(candidates)
                lowered = lowered[: m.start()] + rep + lowered[m.end() :]
                applied += 1

    noisy = strip_accents(lowered)
    noisy = re.sub(r"\s+", " ", noisy).strip()
    return noisy, applied


def token_edit_distance(a_tokens: list[str], b_tokens: list[str]) -> int:
    n, m = len(a_tokens), len(b_tokens)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if a_tokens[i - 1] == b_tokens[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


class StatisticalVietnameseRestorer:
    """
    Bộ khôi phục dấu tiếng Việt + bung viết tắt dùng thống kê Bigram Viterbi học từ tập Train.
    Được dùng làm bước tiền xử lý cho Baseline Cascade (Restorer -> JointIDSF + PhoBERT).
    """

    REVERSE_ABBREV: list[tuple[str, str]] = [
        ("2 chieu", "khứ hồi"),
        ("1 chieu", "một chiều"),
        ("sb tsn", "sân bay tân sơn nhất"),
        ("sb nb", "sân bay nội bài"),
        ("tphcm", "thành phố hồ chí minh"),
        ("hcm", "thành phố hồ chí minh"),
        ("sg", "thành phố hồ chí minh"),
        ("hn", "hà nội"),
        ("dn", "đà nẵng"),
        ("hp", "hải phòng"),
        ("nt", "nha trang"),
        ("dl", "đà lạt"),
        ("ct", "cần thơ"),
        ("pq", "phú quốc"),
        ("hl", "hạ long"),
        ("bmt", "buôn ma thuột"),
        ("tsn", "tân sơn nhất"),
        ("vna", "vietnam airlines"),
        ("vj", "vietjet"),
        ("t2", "thứ hai"),
        ("t3", "thứ ba"),
        ("t4", "thứ tư"),
        ("t5", "thứ năm"),
        ("t6", "thứ sáu"),
        ("t7", "thứ bảy"),
        ("cn", "chủ nhật"),
        ("cb", "chuyến bay"),
        ("sb", "sân bay"),
        ("tp", "thành phố"),
        ("ko", "không"),
        ("k", "không"),
        ("dc", "được"),
        ("trc", "trước"),
        ("nhg", "những"),
        ("vs", "với"),
    ]

    def __init__(self) -> None:
        self.candidates: dict[str, Counter[str]] = defaultdict(Counter)
        self.unigram: Counter[str] = Counter()
        self.bigram: Counter[tuple[str, str]] = Counter()
        self.total_tokens: int = 0

    def fit(self, clean_sentences: list[str]) -> None:
        for sent in clean_sentences:
            toks = sent.strip().lower().split()
            prev = "<BOS>"
            for w in toks:
                base = strip_accents(w)
                self.candidates[base][w] += 1
                self.unigram[w] += 1
                self.bigram[(prev, w)] += 1
                self.total_tokens += 1
                prev = w

    def restore(self, noisy_sentence: str, expand_abbrev: bool = True) -> str:
        import math

        s = noisy_sentence.strip().lower()
        if expand_abbrev:
            for short, full in self.REVERSE_ABBREV:
                s = re.sub(r"(?<!\w)" + re.escape(short) + r"(?!\w)", full, s)

        raw_toks = s.split()
        if not raw_toks:
            return ""

        # Viterbi decoding trên lưới ứng viên có dấu
        beam: dict[str, tuple[float, list[str]]] = {"<BOS>": (0.0, [])}
        vocab_size = max(len(self.unigram), 1)

        for tok in raw_toks:
            # Nếu từ đã có dấu sẵn (do bước bung viết tắt), giữ nguyên
            if count_accented_chars(tok) > 0:
                cand_list = [tok]
            else:
                base = strip_accents(tok)
                if base in self.candidates:
                    cand_list = [w for w, _ in self.candidates[base].most_common(6)]
                else:
                    cand_list = [tok]

            new_beam: dict[str, tuple[float, list[str]]] = {}
            for cand in cand_list:
                best_score = -1e18
                best_path: list[str] = []
                uni_c = self.unigram[cand] + 0.5
                for prev_w, (prev_score, prev_path) in beam.items():
                    bi_c = self.bigram[(prev_w, cand)]
                    prev_uni = self.unigram[prev_w] if prev_w != "<BOS>" else len(self.candidates)
                    prob = (bi_c + 0.15 * (uni_c / (self.total_tokens + vocab_size))) / (prev_uni + 0.15)
                    score = prev_score + math.log(max(prob, 1e-12))
                    if score > best_score:
                        best_score = score
                        best_path = prev_path + [cand]
                new_beam[cand] = (best_score, best_path)

            # Giữ top-6 nhánh tốt nhất
            beam = dict(sorted(new_beam.items(), key=lambda kv: kv[1][0], reverse=True)[:6])

        best_final = max(beam.values(), key=lambda item: item[0])[1]
        return " ".join(best_final)
