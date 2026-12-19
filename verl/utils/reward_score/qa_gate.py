# 게이트형 턴 단위 보상 ([4주차] 모델 고도화 문서 기준)
#
# 이 파일은 torch 없이 문자열만 다룬다.
# 입력은 항상 "응답 부분" 텍스트다. 프롬프트 안의 예시 <answer>, <search> 를
# 잘못 읽지 않도록, 프롬프트는 RewardManager 에서 잘라내고 넘긴다.
#
# 변형 (실행 인자 reward_cfg.variant)
#   A      결과 EM,   턴 0
#   B      결과 EM,   턴 -lambda_b (모든 검색)
#   C      결과 EM,   턴 -mu * dup_j
#   cgate  결과 gate, 턴 -beta * dup_j / N                      (gamma 는 0 으로 둔다)
#   bgate  결과 gate, 턴 -gamma * extra_j / N_max
#   dgate  결과 gate, 턴 -beta * dup_j / N - gamma * extra_j / N_max
#
# gate 결과 보상 (마지막 토큰)
#   F = 0          -> -lambda_f
#   F = 1, EM = 0  -> 0   (검색 비용도 0)
#   F = 1, EM = 1  -> 1   (검색 비용은 각 </search> 토큰에 따로 붙는다)
#   총점 = 1 - beta * W - gamma * P(N)
#
# <search_hyde> 도 검색 한 번으로 똑같이 센다.

import re
import string
from dataclasses import dataclass, field
from typing import Dict, List, Optional

VARIANTS = ('A', 'B', 'C', 'cgate', 'bgate', 'dgate')
GATE_VARIANTS = ('cgate', 'bgate', 'dgate')

SEARCH_TAGS = ('search', 'search_hyde')

# 응답을 블록 단위로 자른다
_BLOCK_RE = re.compile(r'<(think|search_hyde|search|information|answer)>(.*?)</\1>', re.DOTALL)
# 형식 F: think -> (검색 -> information -> think)* -> answer
_FORMAT_RE = re.compile(r'^T(SIT)*A$')
_TAG_LETTER = {'think': 'T', 'search': 'S', 'search_hyde': 'S', 'information': 'I', 'answer': 'A'}
# 검색 결과 문자열: "Doc 1(Title: ...) text\nDoc 2(Title: ...) text\n"
_DOC_SPLIT_RE = re.compile(r'(?:^|\n)Doc \d+\(Title:')
_PUNCT = set(string.punctuation)
# 검색을 닫는 태그. 턴 보상을 줄 토큰 위치를 찾을 때 쓴다
CLOSE_SEARCH_RE = re.compile(r'</search(?:_hyde)?>')

# 롤아웃이 잘못된 행동 뒤에 끼워 넣는 안내문 (search_r1/llm_agent/generation.py 가 이 상수로 만든다).
# 안내문 안에 "<search> and </search>", "<answer> and </answer>" 가 글자 그대로 있어서
# 블록을 찾기 전에 지워야 한다. 응답 길이 제한으로 끝이 잘린 안내문도 지운다.
INVALID_ACTION_START = '\nMy previous action is invalid. '
INVALID_ACTION_END = 'Let me try again.\n'
_INVALID_ACTION_RE = re.compile(
    re.escape(INVALID_ACTION_START.strip()) + r'.*?(?:' + re.escape(INVALID_ACTION_END.strip()) + r'|\Z)',
    re.DOTALL)


@dataclass
class RewardConfig:
    variant: str = 'A'
    lambda_f: float = 0.1   # 형식 오류 페널티 (gate)
    lambda_b: float = 0.1   # B 변형의 검색 1회당 페널티 (문서의 lambda)
    mu: float = 0.1         # C 변형의 중복 페널티
    beta: float = 0.2       # W 가중치
    gamma: float = 0.2      # P(N) 가중치 (cgate 에서는 0)
    n_max: int = 4
    n0: int = 1             # 그룹이 없을 때 무료 검색 수
    tau_q: float = 0.8      # 검색어 Jaccard 임계값
    tau_d: float = 0.66     # 문서 중복 비율 임계값
    doc_key_chars: int = 300

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f'unknown reward variant {self.variant!r}, choose from {VARIANTS}')
        if self.variant in GATE_VARIANTS:
            assert self.beta_eff + self.gamma_eff < 1, \
                f'beta + gamma must be < 1 (got {self.beta_eff} + {self.gamma_eff})'

    @property
    def beta_eff(self) -> float:
        return self.beta if self.variant in ('cgate', 'dgate') else 0.0

    @property
    def gamma_eff(self) -> float:
        return self.gamma if self.variant in ('bgate', 'dgate') else 0.0


@dataclass
class SearchCall:
    tag: str                 # 'search' 또는 'search_hyde'
    query: str
    info: str                # 뒤따르는 <information> 내용 ('' 이면 없음)
    close_count: int         # 응답 처음부터 이 검색의 닫는 태그까지 나온 닫는 태그 수 (1부터)
    dup: int = 0
    dup_reason: str = ''     # 'empty' | 'query' | 'doc' | ''
    extra: int = 0
    cost: float = 0.0        # 이 검색의 </search> 토큰에 줄 턴 보상


@dataclass
class ParsedResponse:
    format_ok: int
    answer: Optional[str]
    searches: List[SearchCall] = field(default_factory=list)
    invalid_actions: int = 0     # 응답에 끼어 있던 잘못된 행동 안내문 수 (1개 이상이면 F=0)

    @property
    def n(self) -> int:
        return len(self.searches)

    @property
    def n_dup(self) -> int:
        return sum(s.dup for s in self.searches)

    @property
    def n_u(self) -> int:
        return self.n - self.n_dup


# ---------------------------------------------------------------- 정답 판정

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def em_check(prediction: Optional[str], golden_answers) -> int:
    if prediction is None:
        return 0
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    pred = normalize_answer(prediction)
    return int(any(normalize_answer(g) == pred for g in golden_answers))


# ---------------------------------------------------------------- 파싱

def mask_invalid_action_messages(response: str):
    """안내문을 같은 길이의 공백으로 바꾼다. 위치가 그대로라서 close_count 는 원문 기준으로 센다
    (RewardManager 가 원문 토큰에서 닫는 태그 개수로 턴 보상 위치를 찾기 때문). (바꾼 문자열, 안내문 수)"""
    count = 0

    def blank(m):
        nonlocal count
        count += 1
        return ' ' * len(m.group(0))
    return _INVALID_ACTION_RE.sub(blank, response), count


def parse_response(response: str) -> ParsedResponse:
    """응답 텍스트를 블록으로 나누고 형식 F, 답, 검색 목록을 뽑는다."""
    raw = response
    response, invalid_actions = mask_invalid_action_messages(raw)
    letters = []
    free_text = False
    pos = 0
    blocks = []
    for m in _BLOCK_RE.finditer(response):
        if response[pos:m.start()].strip():
            free_text = True   # 태그 밖 자유 텍스트
        blocks.append((m.group(1), m.group(2), m.end()))
        letters.append(_TAG_LETTER[m.group(1)])
        pos = m.end()
    if response[pos:].strip():
        free_text = True

    # 안내문이 있었으면 (= 잘못된 행동을 했으면) F=0
    format_ok = int((not free_text) and not invalid_actions and bool(_FORMAT_RE.match(''.join(letters))))

    answers = [c for t, c, _ in blocks if t == 'answer']
    answer = answers[-1].strip() if answers else None

    searches = []
    for i, (tag, content, end) in enumerate(blocks):
        if tag in SEARCH_TAGS:
            info = ''
            if i + 1 < len(blocks) and blocks[i + 1][0] == 'information':
                info = blocks[i + 1][1]
            close_count = len(CLOSE_SEARCH_RE.findall(raw[:end]))
            searches.append(SearchCall(tag=tag, query=content.strip(), info=info, close_count=close_count))
    return ParsedResponse(format_ok=format_ok, answer=answer, searches=searches, invalid_actions=invalid_actions)


def _query_tokens(q: str) -> set:
    return set(normalize_answer(q).split())


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _doc_keys(info: str, n_chars: int) -> List[str]:
    keys = []
    for part in _DOC_SPLIT_RE.split(info):
        part = ' '.join(part.lower().split())
        if part:
            keys.append(part[:n_chars])
    return keys


def mark_duplicates(parsed: ParsedResponse, cfg: RewardConfig) -> None:
    """dup_j 판정: 빈 검색어 / 검색어 Jaccard / 문서 중복 중 하나라도 해당하면 1."""
    prev_queries: List[set] = []
    seen_docs = set()
    for j, s in enumerate(parsed.searches):
        q_tokens = _query_tokens(s.query)
        keys = _doc_keys(s.info, cfg.doc_key_chars)
        if not s.query:
            s.dup, s.dup_reason = 1, 'empty'          # 첫 검색이어도 중복
        elif j >= 1 and any(_jaccard(q_tokens, p) >= cfg.tau_q for p in prev_queries):
            s.dup, s.dup_reason = 1, 'query'
        elif j >= 1 and keys and sum(k in seen_docs for k in keys) / len(keys) >= cfg.tau_d:
            s.dup, s.dup_reason = 1, 'doc'
        prev_queries.append(q_tokens)
        seen_docs.update(keys)


def mark_extras(parsed: ParsedResponse, n_star: int, cfg: RewardConfig) -> None:
    """extra_j = 1: n* 를 넘는 고유 검색 (최대 N_max 개)."""
    unique_seen = 0
    extras = 0
    for s in parsed.searches:
        if s.dup:
            continue
        unique_seen += 1
        if unique_seen > n_star and extras < cfg.n_max:
            s.extra = 1
            extras += 1


# ---------------------------------------------------------------- 보상

@dataclass
class TrajectoryReward:
    outcome: float              # 마지막 토큰 보상
    parsed: ParsedResponse
    em: int
    n_star: int

    @property
    def turn_costs(self) -> List[float]:
        return [s.cost for s in self.parsed.searches]

    @property
    def total(self) -> float:
        return self.outcome + sum(self.turn_costs)


def analyze(response: str, ground_truth, cfg: RewardConfig) -> Dict:
    """n* 를 정하기 전 단계: 파싱 + 정답 + 중복 판정."""
    parsed = parse_response(response)
    targets = ground_truth['target'] if isinstance(ground_truth, dict) else ground_truth
    em = em_check(parsed.answer, targets)
    mark_duplicates(parsed, cfg)
    return {'parsed': parsed, 'em': em}


def finalize(parsed: ParsedResponse, em: int, n_star: int, cfg: RewardConfig) -> TrajectoryReward:
    """n* 가 정해진 뒤 결과 보상과 턴 보상을 계산한다."""
    v = cfg.variant
    mark_extras(parsed, n_star, cfg)
    n = parsed.n

    if v in GATE_VARIANTS:
        if not parsed.format_ok:
            outcome = -cfg.lambda_f
        elif not em:
            outcome = 0.0
        else:
            outcome = 1.0
            for s in parsed.searches:   # 정답일 때만 검색 비용을 켠다
                cost = 0.0
                if cfg.beta_eff:
                    cost -= cfg.beta_eff * s.dup / n
                if cfg.gamma_eff:
                    cost -= cfg.gamma_eff * s.extra / cfg.n_max
                s.cost = cost
    else:
        outcome = float(em)
        for s in parsed.searches:
            if v == 'B':
                s.cost = -cfg.lambda_b
            elif v == 'C':
                s.cost = -cfg.mu * s.dup
    return TrajectoryReward(outcome=outcome, parsed=parsed, em=em, n_star=n_star)


def compute_n_star(group_items: List[Dict], cfg: RewardConfig) -> int:
    """같은 질문 그룹의 샘플이 2개 이상이면 정답 궤적들의 N_u 최솟값, 아니면 n0."""
    if len(group_items) < 2:
        return cfg.n0
    correct = [it['parsed'].n_u for it in group_items if it['em'] and it['parsed'].format_ok]
    return min(correct) if correct else cfg.n0


def score_batch(responses: List[str], ground_truths: List, group_ids: Optional[List], cfg: RewardConfig
                ) -> List[TrajectoryReward]:
    """배치 전체 점수. group_ids 가 없으면 모두 n0 를 쓴다 (PPO, 검증)."""
    items = [analyze(r, g, cfg) for r, g in zip(responses, ground_truths)]
    n_stars = [cfg.n0] * len(items)
    if group_ids is not None:
        groups: Dict = {}
        for i, gid in enumerate(group_ids):
            groups.setdefault(gid, []).append(i)
        for idxs in groups.values():
            ns = compute_n_star([items[i] for i in idxs], cfg)
            for i in idxs:
                n_stars[i] = ns
    return [finalize(it['parsed'], it['em'], ns, cfg) for it, ns in zip(items, n_stars)]


def summarize(results: List[TrajectoryReward]) -> Dict[str, float]:
    """wandb 에 남길 모니터링 지표."""
    k = len(results) or 1
    reasons = {'empty': 0, 'query': 0, 'doc': 0}
    n_search = n_hyde = 0
    for r in results:
        for s in r.parsed.searches:
            n_search += 1
            n_hyde += s.tag == 'search_hyde'
            if s.dup_reason:
                reasons[s.dup_reason] += 1
    W = [r.parsed.n_dup / r.parsed.n if r.parsed.n else 0.0 for r in results]
    ans_len = [len(r.parsed.answer.split()) for r in results if r.parsed.answer is not None]
    out = {
        'reward/total_mean': sum(r.total for r in results) / k,
        'reward/em_mean': sum(r.em for r in results) / k,
        'reward/format_ok_mean': sum(r.parsed.format_ok for r in results) / k,
        'reward/num_search_mean': sum(r.parsed.n for r in results) / k,
        'reward/num_dup_mean': sum(r.parsed.n_dup for r in results) / k,
        'reward/num_unique_mean': sum(r.parsed.n_u for r in results) / k,
        'reward/W_mean': sum(W) / k,
        'reward/n_star_mean': sum(r.n_star for r in results) / k,
        'reward/hyde_ratio': n_hyde / n_search if n_search else 0.0,
        'reward/answer_len_mean': sum(ans_len) / len(ans_len) if ans_len else 0.0,
    }
    for name, c in reasons.items():
        out[f'reward/dup_{name}_per_traj'] = c / k
    return out
