"""NF-ToN-IoT-v2 metadata and configurable Dirichlet client partitions."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = ['PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS', 'OUT_BYTES', 'OUT_PKTS',
    'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS', 'FLOW_DURATION_MILLISECONDS',
    'DURATION_IN', 'DURATION_OUT', 'MIN_TTL', 'MAX_TTL', 'LONGEST_FLOW_PKT',
    'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN', 'SRC_TO_DST_SECOND_BYTES',
    'DST_TO_SRC_SECOND_BYTES', 'RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS',
    'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS', 'SRC_TO_DST_AVG_THROUGHPUT',
    'DST_TO_SRC_AVG_THROUGHPUT', 'NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES',
    'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES', 'NUM_PKTS_1024_TO_1514_BYTES',
    'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'ICMP_TYPE', 'ICMP_IPV4_TYPE', 'DNS_QUERY_ID',
    'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE']
CLASS_NAMES = ['Benign', 'Backdoor', 'DoS', 'DDoS', 'Injection', 'MITM', 'Password',
               'Ransomware', 'Scanning', 'XSS']
FAMILY_IDS = {name.casefold(): i for i, name in enumerate(CLASS_NAMES)}
SPLITS = ('fit', 'validation', 'test')
TASKS = ('binary',)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def config(path=None):
    result = json.loads(Path(path or ROOT/'configs/base.json').read_text(encoding='utf-8-sig'))
    clients = result['clients']
    if not 2 <= len(clients) <= 254 or len(set(clients)) != len(clients):
        raise ValueError('Use between 2 and 254 distinct client names.')
    if any(not isinstance(name, str) or not name or Path(name).name != name
           or name in ('.', '..') or '/' in name or '\\' in name for name in clients):
        raise ValueError('Client names must be plain directory names.')
    if not isinstance(result['max_pool_rows'], int) or result['max_pool_rows'] < 1:
        raise ValueError('Set a positive integer maximum pool size.')
    if result['sampling'] != 'all_clean_attack_then_benign_without_replacement':
        raise ValueError('Keep all clean Attack rows and fill the remaining capacity with Benign.')
    if result['partition']['method'] != 'attack_family_dirichlet' or result['partition']['alpha'] <= 0:
        raise ValueError('Expected attack-family Dirichlet with positive alpha.')
    return result


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def protocol_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def family(label):
    value = str(label).strip().casefold()
    if value not in FAMILY_IDS:
        raise ValueError(f'Unmapped NF-ToN-IoT-v2 attack label: {label!r}')
    return FAMILY_IDS[value]
