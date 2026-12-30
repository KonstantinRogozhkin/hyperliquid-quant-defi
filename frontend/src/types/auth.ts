// Wallet session (SIWE) and read-only API tokens.

export interface AuthorizedWalletEntry {
  address: string;
  label: string;
  default_network: "mainnet" | "testnet" | string;
  source: string;
}

export interface AuthSessionPayload {
  authenticated: boolean;
  address: string | null;
  is_admin: boolean;
  admin_lock_enabled: boolean;
  expires_at_utc: string | null;
  available_accounts: AuthorizedWalletEntry[];
}

export interface ApiTokenIssueResponse {
  token: string;
  token_preview: string;
  scope: string;
  address: string;
  is_admin: boolean;
  ttl_days: number;
  issued_at_utc: string;
  expires_at_utc: string;
}

/** GET /api/v1/auth/api-token/current — last minted token, read back from its HttpOnly cookie. */
export type ApiTokenCurrentResponse = { present: false } | ({ present: true } & ApiTokenIssueResponse);

export interface ApiTokenVerifyResponse {
  valid: boolean;
  scope: string;
  address: string;
  is_admin: boolean;
  expires_at_utc: string;
}
