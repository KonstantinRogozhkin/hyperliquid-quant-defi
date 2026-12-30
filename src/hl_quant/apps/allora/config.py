"""Configuration and topic catalog for Allora Forge 15m Volatility workers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from hl_quant.common.env import data_dir, data_root, env_str

ALLORA_API_KEY_ENV_VAR = "ALLORA_API_KEY"
ALLORA_NETWORK_ENV_VAR = "HL_ALLORA_NETWORK"
ALLORA_CACHE_DIR_ENV_VAR = "HL_ALLORA_CACHE_DIR"
ALLORA_GRPC_URL_ENV_VAR = "HL_ALLORA_GRPC_URL"
ALLORA_GRPC_URLS_ENV_VAR = "HL_ALLORA_GRPC_URLS"
ALLORA_WEBSOCKET_URL_ENV_VAR = "HL_ALLORA_WEBSOCKET_URL"
ALLORA_REST_URL_ENV_VAR = "HL_ALLORA_REST_URL"
DEFAULT_TESTNET_REST_URL = "https://allora-testnet-api.polkachu.com"
DEFAULT_TESTNET_REST_URLS: tuple[str, ...] = (
    "https://allora-testnet-api.polkachu.com",
    "https://allora-api.testnet.allora.network",
)
DEFAULT_MAINNET_REST_URL = "https://allora-api.mainnet.allora.network"
DEFAULT_TESTNET_GRPC_URLS: tuple[str, ...] = (
    "grpc+http://allora-testnet-grpc.polkachu.com:26790",
    "grpc+https://allora-grpc.testnet.allora.network:443",
)
VALID_NETWORKS: tuple[str, ...] = ("testnet", "mainnet")


@dataclass(frozen=True)
class AlloraTopicSpec:
    """Static definition of a mirrored Testnet/Mainnet Allora 15m volatility topic."""

    name: str
    asset: str
    testnet_topic_id: int
    mainnet_topic_id: int
    horizon_minutes: int
    interval_minutes: int
    binance_symbol: str
    loss_method: str = "mse"
    use_btc_spillover: bool = False
    epoch_length_blocks: int | None = None

    def topic_id_for(self, network: str) -> int:
        if network == "testnet":
            return self.testnet_topic_id
        if network == "mainnet":
            return self.mainnet_topic_id
        raise ValueError(f"Unsupported Allora network: {network!r}; expected one of {VALID_NETWORKS}")


DEFAULT_VOL_TOPICS: tuple[AlloraTopicSpec, ...] = (
    AlloraTopicSpec(
        name="BTC_15M_VOL",
        asset="BTC",
        testnet_topic_id=79,
        mainnet_topic_id=20,
        horizon_minutes=15,
        interval_minutes=1,
        binance_symbol="BTCUSDT",
        epoch_length_blocks=60,
    ),
    AlloraTopicSpec(
        name="ETH_15M_VOL",
        asset="ETH",
        testnet_topic_id=80,
        mainnet_topic_id=21,
        horizon_minutes=15,
        interval_minutes=1,
        binance_symbol="ETHUSDT",
        use_btc_spillover=True,
        epoch_length_blocks=60,
    ),
    AlloraTopicSpec(
        name="XRP_15M_VOL",
        asset="XRP",
        testnet_topic_id=81,
        mainnet_topic_id=22,
        horizon_minutes=15,
        interval_minutes=1,
        binance_symbol="XRPUSDT",
        use_btc_spillover=True,
        epoch_length_blocks=60,
    ),
    AlloraTopicSpec(
        name="SOL_15M_VOL",
        asset="SOL",
        testnet_topic_id=82,
        mainnet_topic_id=23,
        horizon_minutes=15,
        interval_minutes=1,
        binance_symbol="SOLUSDT",
        use_btc_spillover=True,
        epoch_length_blocks=60,
    ),
)


def default_allora_cache_dir() -> Path:
    explicit = env_str(ALLORA_CACHE_DIR_ENV_VAR, "").strip()
    if explicit:
        return Path(explicit)
    resolved_root = data_root()
    if resolved_root:
        return Path(resolved_root) / "hl_allora"
    return Path(data_dir() or "data") / "paper" / "hl_allora"


def default_allora_wallet_dir() -> Path:
    return Path.home() / ".local" / "share" / "hl_quant" / "allora"


def _validate_network(raw: str) -> str:
    net = raw.strip().lower()
    if net not in VALID_NETWORKS:
        raise ValueError(f"Unsupported Allora network: {raw!r}; expected one of {VALID_NETWORKS}")
    return net


@dataclass(frozen=True)
class AlloraVolConfig:
    """Runtime configuration for Allora 15m Volatility training and worker inference."""

    network: str = "testnet"
    cache_dir: Path = Path("data/paper/hl_allora")
    wallet_dir: Path | None = None
    lookback_days: int = 365
    micro_lookback_days: int = 30
    inference_lookback_days: int = 2
    retrain_hours: float = 168.0
    ridge_weight: float = 0.55
    ridge_alpha: float = 50.0
    min_vol_floor: float = 1e-4
    stride_minutes: int = 5
    val_fraction: float = 0.20
    purge_minutes: int = 16
    polling_interval_secs: int = 10
    grpc_url: str | None = None
    grpc_urls: tuple[str, ...] = ()
    websocket_url: str | None = None
    rest_url: str | None = None
    congestion_aware_fees: bool = False
    simulate_gas_from_start: bool = False
    base_gas: int = 220_000
    gas_adjustment: float = 1.2
    sanity_check_enabled: bool = False
    submit_transient_max_retries: int = 6
    submit_transient_retry_base_secs: float = 3.0
    submit_transient_retry_max_secs: float = 18.0
    tx_wait_min_timeout_secs: float = 65.0
    account_sequence_retry_delay_secs: float = 1.5
    query_timeout_secs: int = 12
    gas_price_cache_ttl_secs: int = 60
    grpc_max_connection_age_secs: int = 7200
    grpc_drain_window_secs: int = 30

    def __post_init__(self) -> None:
        object.__setattr__(self, "network", _validate_network(self.network))
        if not (0.0 <= self.ridge_weight <= 1.0):
            raise ValueError(f"ridge_weight must be in [0, 1], got {self.ridge_weight}")
        if self.lookback_days < 3:
            raise ValueError(f"lookback_days must be >= 3, got {self.lookback_days}")
        if self.stride_minutes < 1:
            raise ValueError(f"stride_minutes must be >= 1, got {self.stride_minutes}")
        if self.polling_interval_secs < 5:
            raise ValueError(f"polling_interval_secs must be >= 5, got {self.polling_interval_secs}")
        if self.base_gas <= 0:
            raise ValueError(f"base_gas must be > 0, got {self.base_gas}")
        if not math.isfinite(self.gas_adjustment) or self.gas_adjustment < 1.0:
            raise ValueError(f"gas_adjustment must be a finite value >= 1.0, got {self.gas_adjustment}")
        if self.query_timeout_secs < 1:
            raise ValueError(f"query_timeout_secs must be >= 1, got {self.query_timeout_secs}")
        if self.gas_price_cache_ttl_secs < 1:
            raise ValueError(f"gas_price_cache_ttl_secs must be >= 1, got {self.gas_price_cache_ttl_secs}")
        if self.grpc_max_connection_age_secs < 60:
            raise ValueError(
                f"grpc_max_connection_age_secs must be >= 60, got {self.grpc_max_connection_age_secs}"
            )
        if self.grpc_drain_window_secs < 1:
            raise ValueError(f"grpc_drain_window_secs must be >= 1, got {self.grpc_drain_window_secs}")
        if self.submit_transient_max_retries < 0:
            raise ValueError(
                f"submit_transient_max_retries must be >= 0, got {self.submit_transient_max_retries}"
            )
        if self.submit_transient_retry_base_secs <= 0.0:
            raise ValueError(
                f"submit_transient_retry_base_secs must be > 0, got {self.submit_transient_retry_base_secs}"
            )
        if self.submit_transient_retry_max_secs < self.submit_transient_retry_base_secs:
            raise ValueError(
                "submit_transient_retry_max_secs must be >= submit_transient_retry_base_secs, "
                f"got {self.submit_transient_retry_max_secs} < {self.submit_transient_retry_base_secs}"
            )
        if not math.isfinite(self.tx_wait_min_timeout_secs) or self.tx_wait_min_timeout_secs < 10.0:
            raise ValueError(
                f"tx_wait_min_timeout_secs must be a finite value >= 10.0, got {self.tx_wait_min_timeout_secs}"
            )
        if (
            not math.isfinite(self.account_sequence_retry_delay_secs)
            or self.account_sequence_retry_delay_secs < 0.0
        ):
            raise ValueError(
                "account_sequence_retry_delay_secs must be a finite value >= 0, "
                f"got {self.account_sequence_retry_delay_secs}"
            )

    @property
    def effective_grpc_urls(self) -> tuple[str, ...]:
        ordered: list[str] = []
        if self.grpc_url and self.grpc_url.strip():
            ordered.append(self.grpc_url.strip())
        for raw in self.grpc_urls:
            item = raw.strip()
            if item and item not in ordered:
                ordered.append(item)
        if ordered:
            return tuple(ordered)
        return DEFAULT_TESTNET_GRPC_URLS if self.network == "testnet" else ()

    @property
    def effective_rest_urls(self) -> tuple[str, ...]:
        if self.rest_url and self.rest_url.strip():
            return (self.rest_url.strip().rstrip("/"),)
        if self.network == "testnet":
            return DEFAULT_TESTNET_REST_URLS
        return (DEFAULT_MAINNET_REST_URL,)

    @property
    def effective_rest_url(self) -> str:
        return self.effective_rest_urls[0]

    @property
    def wallet_path(self) -> Path:
        base = default_allora_wallet_dir() if self.wallet_dir is None else self.wallet_dir
        return base / f"wallet_{self.network}.mnemonic"

    def topic_wallet_path(self, spec: AlloraTopicSpec) -> Path:
        """Return isolated wallet path per topic; BTC reuses the primary funded wallet."""
        if spec.asset == "BTC":
            return self.wallet_path
        base = default_allora_wallet_dir() if self.wallet_dir is None else self.wallet_dir
        return base / f"wallet_{self.network}_{spec.asset.lower()}.mnemonic"

    @classmethod
    def from_env(
        cls,
        *,
        network: str | None = None,
        cache_dir: Path | None = None,
        lookback_days: int = 365,
        retrain_hours: float = 168.0,
    ) -> AlloraVolConfig:
        resolved_net = _validate_network(network or env_str(ALLORA_NETWORK_ENV_VAR, "testnet"))
        resolved_cache = default_allora_cache_dir() if cache_dir is None else Path(cache_dir)
        grpc_url = env_str(ALLORA_GRPC_URL_ENV_VAR, "").strip() or None
        raw_grpc_urls = env_str(ALLORA_GRPC_URLS_ENV_VAR, "").strip()
        grpc_urls = tuple(u.strip() for u in raw_grpc_urls.split(",") if u.strip())
        websocket_url = env_str(ALLORA_WEBSOCKET_URL_ENV_VAR, "").strip() or None
        rest_url = env_str(ALLORA_REST_URL_ENV_VAR, "").strip() or None
        return cls(
            network=resolved_net,
            cache_dir=resolved_cache,
            lookback_days=lookback_days,
            retrain_hours=retrain_hours,
            grpc_url=grpc_url,
            grpc_urls=grpc_urls,
            websocket_url=websocket_url,
            rest_url=rest_url,
        )


def resolve_topic_specs(assets: list[str] | tuple[str, ...] | None = None) -> tuple[AlloraTopicSpec, ...]:
    """Filter ``DEFAULT_VOL_TOPICS`` by asset tickers (all 4 when omitted)."""
    if not assets:
        return DEFAULT_VOL_TOPICS
    wanted = {str(a).strip().upper() for a in assets if str(a).strip()}
    selected = tuple(spec for spec in DEFAULT_VOL_TOPICS if spec.asset in wanted)
    if not selected:
        valid = ", ".join(s.asset for s in DEFAULT_VOL_TOPICS)
        raise ValueError(f"No matching Allora volatility topics for {sorted(wanted)}; valid assets: {valid}")
    return selected
