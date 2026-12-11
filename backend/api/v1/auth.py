"""auth.py - Authentication & Session Management Endpoints.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ...config import BackendSettings
from ...db.exceptions import DuplicateEntityError, PersistenceValidationError
from ...db.models import User
from ...db.services.auth_service import AuthService
from ...dependencies import get_app_settings
from ...schemas.auth import (
    LoginRequest,
    LogoutRequest,
    LogoutResponse,
    RefreshTokenRequest,
    RegisterRequest,
    TokenPairResponse,
    UserResponse,
)
from ...security.dependencies import get_auth_service, get_current_user
from ...security.exceptions import AuthenticationError, AuthorizationError, PasswordPolicyError
from ...security.tokens import decode_access_token, revoke_access_token

_bearer_scheme = HTTPBearer(auto_error=False)

router = APIRouter(prefix="/auth")


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register User",
    description="Creates a new AutoOps user account with Argon2id password hashing.",
)
def register(
    payload: RegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    try:
        user = auth_service.register_user(
            email=payload.email,
            display_name=payload.display_name,
            password=payload.password,
        )
        return UserResponse.model_validate(user)
    except DuplicateEntityError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (PasswordPolicyError, PersistenceValidationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/login",
    response_model=TokenPairResponse,
    status_code=status.HTTP_200_OK,
    summary="User Login",
    description="Authenticates user credentials and issues a JWT access token and refresh token.",
)
def login(
    payload: LoginRequest,
    request: Request,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    tracker = getattr(request.app.state, "login_tracker", None)
    client_ip = request.client.host if request.client else "unknown"
    norm_email = payload.email.strip().lower() if isinstance(payload.email, str) else ""
    attempt_key = f"{norm_email}:{client_ip}"

    if tracker is not None:
        locked, retry_after = tracker.is_locked(attempt_key)
        if locked:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts. Please retry later.",
                headers={"Retry-After": str(retry_after)},
            )

    try:
        user, access_token, refresh_token, expires_in = auth_service.login(
            email=payload.email,
            password=payload.password,
        )
        if tracker is not None:
            tracker.record_success(attempt_key)
        return TokenPairResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            token_type="bearer",
            expires_in=expires_in,
            user=UserResponse.model_validate(user),
        )
    except AuthenticationError as exc:
        if tracker is not None:
            locked, retry_after = tracker.record_failure(attempt_key)
            if locked:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Please retry later.",
                    headers={"Retry-After": str(retry_after)},
                ) from exc
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@router.post(
    "/refresh",
    response_model=TokenPairResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh Session Tokens",
    description="Rotates a valid refresh token and detects token reuse/replay.",
)
def refresh_tokens(
    payload: RefreshTokenRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    try:
        user, access_token, new_refresh_token, expires_in = auth_service.refresh_session(
            raw_refresh_token=payload.refresh_token,
        )
        return TokenPairResponse(
            access_token=access_token,
            refresh_token=new_refresh_token,
            token_type="bearer",
            expires_in=expires_in,
            user=UserResponse.model_validate(user),
        )
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Logout & Revoke Session",
    description="Revokes the active refresh token (or all refresh tokens for the current user).",
)
def logout(
    payload: LogoutRequest | None = None,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    current_user: User = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
    settings: BackendSettings = Depends(get_app_settings),
) -> LogoutResponse:
    try:
        raw_token = payload.refresh_token if payload is not None else None
        auth_service.logout(user=current_user, raw_refresh_token=raw_token)
        if credentials is not None and credentials.credentials:
            try:
                claims = decode_access_token(credentials.credentials, settings)
                revoke_access_token(claims.get("jti", ""), claims.get("exp"))
            except Exception:
                pass
        return LogoutResponse(message="Logged out successfully.")
    except AuthorizationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Current User Profile",
    description="Returns the authenticated user's profile without sensitive credentials.",
)
def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    return UserResponse.model_validate(current_user)
