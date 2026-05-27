from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader
from app.config import settings

# Định nghĩa header cho API key
api_key_header = APIKeyHeader(name="API-Key", auto_error=False)

async def verify_api_key(api_key: str = Security(api_key_header)):
    """
    Hàm xác thực API key
    """
    if api_key != settings.API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Could not validate API Key"
        )
    return api_key

# Sử dụng như một dependency
get_api_key = verify_api_key