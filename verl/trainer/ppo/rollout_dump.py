# 응답 저장(rollout dump)과 검색 조합별 세부 지표
#
# torch, numpy, verl 없이 동작한다 (단위 테스트에서 파일만 읽어 쓴다).
# 응답 파싱은 하지 않는다: qa_gate.score_batch 가 돌려준 TrajectoryReward
# (parse_response 결과 포함)를 그대로 받아 jsonl 한 줄과 지표로 바꾼다.

import json
import os
from typing import Dict, List, Optional

COMBOS = ('only_search', 'only_hyde', 'mixed', 'no_search')


def extract_question(prompt_text: str) -> str:
    """프롬프트의 마지막 "Question:" 뒤 텍스트. 채팅 템플릿의 <|im_end|> 등 특수 토큰 앞에서 자른다."""
    key = 'Question:'
    pos = prompt_text.rfind(key)
    if pos < 0:
        return ''
    q = prompt_text[pos + len(key):]
    cut = q.find('<|')
    if cut >= 0:
        q = q[:cut]
    return q.strip()


def to_plain(x):
    """numpy 배열/스칼라를 json 으로 쓸 수 있는 파이썬 값으로 바꾼다."""
    if hasattr(x, 'tolist'):
        return x.tolist()
    if isinstance(x, dict):
        return {k: to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    return x


def golden_from_ground_truth(ground_truth):
    targets = ground_truth['target'] if isinstance(ground_truth, dict) else ground_truth
    targets = to_plain(targets)
    if isinstance(targets, str):
        targets = [targets]
    return list(targets)


def search_combo(search_count: int, hyde_count: int) -> str:
    if search_count and hyde_count:
        return 'mixed'
    if search_count:
        return 'only_search'
    if hyde_count:
        return 'only_hyde'
    return 'no_search'


def make_record(result, response: str, data_source: str, ground_truth, prompt_text: str = '',
                row_index: Optional[int] = None, extra_index=None) -> Dict:
    """TrajectoryReward 하나 -> jsonl 한 줄 (index 는 저장할 때 trainer 가 정한다)."""
    parsed = result.parsed
    actions = [{'type': s.tag, 'query': s.query} for s in parsed.searches]
    hyde_count = sum(a['type'] == 'search_hyde' for a in actions)
    search_count = sum(a['type'] == 'search' for a in actions)
    return {
        'row_index': row_index,
        'extra_index': to_plain(extra_index),
        'data_source': str(data_source),
        'question': extract_question(prompt_text),
        'golden_answers': golden_from_ground_truth(ground_truth),
        'response': response,
        'actions': actions,
        'num_search': parsed.n,
        'hyde_count': hyde_count,
        'search_count': search_count,
        'answer': parsed.answer,
        'em': int(result.em),
        'format_ok': int(parsed.format_ok),
        'invalid_actions': int(getattr(parsed, 'invalid_actions', 0)),   # 잘못된 행동 안내문 수 (>0 이면 F=0)
        'F': int(parsed.format_ok),
        'N': parsed.n,
        'N_dup': parsed.n_dup,
        'n_star': result.n_star,
        'turn_costs': [float(c) for c in result.turn_costs],
        'outcome': float(result.outcome),
        'total': float(result.total),
    }


def detail_metrics(records: List[Dict], prefix: str = '') -> Dict[str, float]:
    """데이터셋별 hyde 비율, 검색 조합별 정답률과 비율. 해당 응답이 0개인 지표는 넣지 않는다.

    reward/hyde_ratio/{ds}   검색을 1번 이상 한 응답마다 hyde_count / num_search 를 구해 평균
    reward/em/{combo}        그 조합을 쓴 응답의 EM 평균
    reward/combo_ratio/{combo}  전체 응답 중 그 조합의 비율
    """
    out = {}
    ratios: Dict[str, List[float]] = {}
    for r in records:
        if r['num_search'] > 0:
            ratios.setdefault(r['data_source'], []).append(r['hyde_count'] / r['num_search'])
    for ds, vals in ratios.items():
        out[f'{prefix}reward/hyde_ratio/{ds}'] = sum(vals) / len(vals)

    total = len(records)
    by_combo: Dict[str, List[int]] = {}
    for r in records:
        by_combo.setdefault(search_combo(r['search_count'], r['hyde_count']), []).append(r['em'])
    for combo in COMBOS:
        ems = by_combo.get(combo)
        if not ems:
            continue
        out[f'{prefix}reward/em/{combo}'] = sum(ems) / len(ems)
        out[f'{prefix}reward/combo_ratio/{combo}'] = len(ems) / total
    return out


def with_index(records: List[Dict], use_row_index: bool) -> List[Dict]:
    """index 를 맨 앞에 붙인다. 검증(셔플 없음)은 파일 행 번호, 학습(셔플)은 extra_info.index."""
    out = []
    for r in records:
        idx = r.get('row_index') if use_row_index else r.get('extra_index')
        out.append({'index': idx, **r})
    return out


def write_jsonl(path: str, records: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(to_plain(r), ensure_ascii=False) + '\n')
