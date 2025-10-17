# FastAPI Backend Coding Standards

## Overview
This document outlines coding standards and best practices for the FastAPI backend project. Following these guidelines ensures clean, maintainable, and scalable code.

---

## 1. Project Structure

### Recommended Directory Layout
```
backend/
├── src/
│   ├── api/                    # API routes and endpoints
│   │   ├── v1/                # API versioning
│   │   │   ├── __init__.py
│   │   │   ├── endpoints/     # Individual endpoint modules
│   │   │   └── dependencies.py
│   │   └── __init__.py
│   ├── core/                   # Core application configuration
│   │   ├── config.py          # Settings and environment variables
│   │   ├── security.py        # Authentication/authorization
│   │   └── logging.py         # Logging configuration
│   ├── models/                 # Database models (ORM)
│   │   ├── __init__.py
│   │   └── user.py
│   ├── schemas/                # Pydantic schemas (request/response)
│   │   ├── __init__.py
│   │   └── user.py
│   ├── services/               # Business logic layer
│   │   ├── __init__.py
│   │   └── user_service.py
│   ├── repositories/           # Data access layer
│   │   ├── __init__.py
│   │   └── user_repository.py
│   ├── utils/                  # Utility functions and helpers
│   │   ├── __init__.py
│   │   └── validators.py
│   ├── exceptions/             # Custom exception classes
│   │   ├── __init__.py
│   │   └── custom_exceptions.py
│   └── main.py                # Application entry point
├── tests/                      # Test files
│   ├── unit/
│   ├── integration/
│   └── conftest.py
├── alembic/                    # Database migrations
├── .env.example
├── requirements.txt
└── README.md
```

---

## 2. Code Style

### PEP 8 Compliance
- Follow [PEP 8](https://peps.python.org/pep-0008/) for all Python code
- Use 4 spaces for indentation (never tabs)
- Maximum line length: 88 characters (Black formatter standard)
- Use snake_case for functions, variables, and module names
- Use PascalCase for class names
- Use UPPER_CASE for constants

### Formatting Tools
```bash
# Use Black for code formatting
black src/

# Use isort for import sorting
isort src/

# Use flake8 for linting
flake8 src/

# Use mypy for type checking
mypy src/
```

### Import Organization
```python
# Standard library imports
import os
import sys
from datetime import datetime
from typing import List, Optional, Dict, Any

# Third-party imports
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from sqlalchemy import Column, Integer, String

# Local application imports
from src.core.config import settings
from src.models.user import User
from src.schemas.user import UserCreate, UserResponse
from src.services.user_service import UserService
```

---

## 3. Type Hints

### Always Use Type Hints
```python
# Good
def get_user_by_id(user_id: int) -> Optional[User]:
    """Retrieve a user by their ID."""
    return db.query(User).filter(User.id == user_id).first()

def calculate_total(items: List[Dict[str, Any]], tax_rate: float = 0.1) -> float:
    """Calculate total price including tax."""
    subtotal = sum(item["price"] for item in items)
    return subtotal * (1 + tax_rate)

# Bad
def get_user_by_id(user_id):
    return db.query(User).filter(User.id == user_id).first()
```

---

## 4. Pydantic Schemas

### Request/Response Models
```python
from pydantic import BaseModel, Field, EmailStr, validator
from typing import Optional
from datetime import datetime

class UserBase(BaseModel):
    """Base user schema with common fields."""
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=50)
    full_name: Optional[str] = None

class UserCreate(UserBase):
    """Schema for user creation."""
    password: str = Field(..., min_length=8)

    @validator('password')
    def validate_password_strength(cls, v: str) -> str:
        """Ensure password meets security requirements."""
        if not any(char.isdigit() for char in v):
            raise ValueError('Password must contain at least one digit')
        if not any(char.isupper() for char in v):
            raise ValueError('Password must contain at least one uppercase letter')
        return v

class UserResponse(UserBase):
    """Schema for user responses."""
    id: int
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True  # For Pydantic v2 (orm_mode in v1)

class UserUpdate(BaseModel):
    """Schema for partial user updates."""
    email: Optional[EmailStr] = None
    full_name: Optional[str] = None

    class Config:
        from_attributes = True
```

---

## 5. API Endpoints

### RESTful Conventions
```python
from fastapi import APIRouter, Depends, HTTPException, status
from typing import List

from src.schemas.user import UserCreate, UserResponse, UserUpdate
from src.services.user_service import UserService
from src.core.security import get_current_user

router = APIRouter(prefix="/api/v1/users", tags=["users"])

@router.post(
    "/",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new user",
    description="Register a new user in the system"
)
async def create_user(
    user_data: UserCreate,
    user_service: UserService = Depends()
) -> UserResponse:
    """
    Create a new user with the provided information.

    Args:
        user_data: User creation data
        user_service: Injected user service dependency

    Returns:
        UserResponse: Created user details

    Raises:
        HTTPException: If user already exists (409) or validation fails (422)
    """
    try:
        user = await user_service.create_user(user_data)
        return user
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e)
        )

@router.get(
    "/{user_id}",
    response_model=UserResponse,
    summary="Get user by ID"
)
async def get_user(
    user_id: int,
    user_service: UserService = Depends(),
    current_user: User = Depends(get_current_user)
) -> UserResponse:
    """Retrieve a specific user by their ID."""
    user = await user_service.get_user_by_id(user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with ID {user_id} not found"
        )
    return user

@router.get(
    "/",
    response_model=List[UserResponse],
    summary="List all users"
)
async def list_users(
    skip: int = 0,
    limit: int = 100,
    user_service: UserService = Depends()
) -> List[UserResponse]:
    """Retrieve a paginated list of users."""
    return await user_service.get_users(skip=skip, limit=limit)

@router.patch(
    "/{user_id}",
    response_model=UserResponse,
    summary="Update user"
)
async def update_user(
    user_id: int,
    user_data: UserUpdate,
    user_service: UserService = Depends(),
    current_user: User = Depends(get_current_user)
) -> UserResponse:
    """Update user information."""
    user = await user_service.update_user(user_id, user_data)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with ID {user_id} not found"
        )
    return user

@router.delete(
    "/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete user"
)
async def delete_user(
    user_id: int,
    user_service: UserService = Depends(),
    current_user: User = Depends(get_current_user)
) -> None:
    """Delete a user by ID."""
    success = await user_service.delete_user(user_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with ID {user_id} not found"
        )
```

---

## 6. Dependency Injection

### Service Layer Pattern
```python
from typing import Optional
from fastapi import Depends
from sqlalchemy.orm import Session

from src.core.database import get_db
from src.repositories.user_repository import UserRepository
from src.schemas.user import UserCreate, UserUpdate

class UserService:
    """Business logic for user operations."""

    def __init__(self, db: Session = Depends(get_db)):
        self.repository = UserRepository(db)

    async def create_user(self, user_data: UserCreate) -> User:
        """Create a new user with validation."""
        # Check if user already exists
        existing_user = await self.repository.get_by_email(user_data.email)
        if existing_user:
            raise ValueError("User with this email already exists")

        # Hash password before storing
        hashed_password = hash_password(user_data.password)
        user_dict = user_data.model_dump(exclude={"password"})
        user_dict["hashed_password"] = hashed_password

        return await self.repository.create(user_dict)

    async def get_user_by_id(self, user_id: int) -> Optional[User]:
        """Retrieve user by ID."""
        return await self.repository.get_by_id(user_id)

    async def get_users(self, skip: int = 0, limit: int = 100) -> List[User]:
        """Get paginated list of users."""
        return await self.repository.get_all(skip=skip, limit=limit)
```

---

## 7. Repository Pattern

### Data Access Layer
```python
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import select

from src.models.user import User

class UserRepository:
    """Repository for user data access."""

    def __init__(self, db: Session):
        self.db = db

    async def create(self, user_data: Dict[str, Any]) -> User:
        """Create a new user record."""
        user = User(**user_data)
        self.db.add(user)
        await self.db.commit()
        await self.db.refresh(user)
        return user

    async def get_by_id(self, user_id: int) -> Optional[User]:
        """Retrieve user by ID."""
        return await self.db.get(User, user_id)

    async def get_by_email(self, email: str) -> Optional[User]:
        """Retrieve user by email."""
        result = await self.db.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()

    async def get_all(self, skip: int = 0, limit: int = 100) -> List[User]:
        """Get all users with pagination."""
        result = await self.db.execute(
            select(User).offset(skip).limit(limit)
        )
        return result.scalars().all()

    async def update(self, user_id: int, user_data: Dict[str, Any]) -> Optional[User]:
        """Update user record."""
        user = await self.get_by_id(user_id)
        if not user:
            return None

        for key, value in user_data.items():
            if value is not None:
                setattr(user, key, value)

        await self.db.commit()
        await self.db.refresh(user)
        return user

    async def delete(self, user_id: int) -> bool:
        """Delete user record."""
        user = await self.get_by_id(user_id)
        if not user:
            return False

        await self.db.delete(user)
        await self.db.commit()
        return True
```

---

## 8. Exception Handling

### Custom Exceptions
```python
# src/exceptions/custom_exceptions.py
class AppException(Exception):
    """Base exception for application errors."""
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)

class NotFoundException(AppException):
    """Exception raised when resource is not found."""
    def __init__(self, message: str = "Resource not found"):
        super().__init__(message, status_code=404)

class ValidationException(AppException):
    """Exception raised for validation errors."""
    def __init__(self, message: str):
        super().__init__(message, status_code=422)

class UnauthorizedException(AppException):
    """Exception raised for authentication errors."""
    def __init__(self, message: str = "Unauthorized"):
        super().__init__(message, status_code=401)

# Global exception handler in main.py
from fastapi import Request
from fastapi.responses import JSONResponse

@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException):
    """Handle custom application exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.message,
            "status_code": exc.status_code
        }
    )
```

---

## 9. Configuration Management

### Environment-based Settings
```python
# src/core/config.py
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    APP_NAME: str = "FastAPI Application"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 20

    # Security
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    # Logging
    LOG_LEVEL: str = "INFO"

    # External APIs
    EXTERNAL_API_KEY: Optional[str] = None
    EXTERNAL_API_URL: Optional[str] = None

    class Config:
        env_file = ".env"
        case_sensitive = True

@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()

# Usage
settings = get_settings()
```

---

## 10. Logging

### Structured Logging
```python
# src/core/logging.py
import logging
import sys
from typing import Any
from pathlib import Path

def setup_logging(log_level: str = "INFO") -> None:
    """Configure application logging."""

    # Create logs directory if it doesn't exist
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    # Configure logging format
    log_format = (
        "%(asctime)s - %(name)s - %(levelname)s - "
        "%(funcName)s:%(lineno)d - %(message)s"
    )

    # Configure handlers
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / "app.log")
    ]

    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )

# Usage in modules
import logging

logger = logging.getLogger(__name__)

def some_function():
    logger.info("Processing started")
    try:
        # Process logic
        logger.debug("Debug information")
    except Exception as e:
        logger.error(f"Error occurred: {str(e)}", exc_info=True)
        raise
```

---

## 11. Testing

### Unit Tests
```python
# tests/unit/test_user_service.py
import pytest
from unittest.mock import Mock, AsyncMock
from src.services.user_service import UserService
from src.schemas.user import UserCreate

@pytest.fixture
def mock_repository():
    """Create mock repository."""
    return Mock()

@pytest.fixture
def user_service(mock_repository):
    """Create user service with mocked repository."""
    service = UserService(db=Mock())
    service.repository = mock_repository
    return service

@pytest.mark.asyncio
async def test_create_user_success(user_service, mock_repository):
    """Test successful user creation."""
    # Arrange
    user_data = UserCreate(
        email="test@example.com",
        username="testuser",
        password="SecurePass123"
    )
    mock_repository.get_by_email = AsyncMock(return_value=None)
    mock_repository.create = AsyncMock(return_value=Mock(id=1))

    # Act
    result = await user_service.create_user(user_data)

    # Assert
    assert result.id == 1
    mock_repository.create.assert_called_once()

@pytest.mark.asyncio
async def test_create_user_duplicate_email(user_service, mock_repository):
    """Test user creation with duplicate email."""
    # Arrange
    user_data = UserCreate(
        email="existing@example.com",
        username="testuser",
        password="SecurePass123"
    )
    mock_repository.get_by_email = AsyncMock(return_value=Mock(id=1))

    # Act & Assert
    with pytest.raises(ValueError, match="already exists"):
        await user_service.create_user(user_data)
```

---

## 12. Security Best Practices

### Authentication & Authorization
```python
# src/core/security.py
from datetime import datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from src.core.config import settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    return pwd_context.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its hash."""
    return pwd_context.verify(plain_password, hashed_password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a JWT access token."""
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)

async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    """Get current authenticated user from token."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        user_id: int = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    # Retrieve user from database
    user = await get_user_by_id(user_id)
    if user is None:
        raise credentials_exception

    return user
```

---

## 13. Database Models

### SQLAlchemy Models
```python
# src/models/user.py
from sqlalchemy import Column, Integer, String, Boolean, DateTime
from sqlalchemy.sql import func
from src.core.database import Base

class User(Base):
    """User database model."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    username = Column(String, unique=True, index=True, nullable=False)
    full_name = Column(String, nullable=True)
    hashed_password = Column(String, nullable=False)
    is_active = Column(Boolean, default=True)
    is_superuser = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    def __repr__(self) -> str:
        return f"<User(id={self.id}, email={self.email})>"
```

---

## 14. Async/Await Best Practices

```python
# Always use async/await for I/O operations
async def fetch_user_data(user_id: int) -> dict:
    """Fetch user data from external API."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"https://api.example.com/users/{user_id}")
        return response.json()

# Use asyncio.gather for concurrent operations
async def fetch_multiple_users(user_ids: List[int]) -> List[dict]:
    """Fetch multiple users concurrently."""
    tasks = [fetch_user_data(user_id) for user_id in user_ids]
    return await asyncio.gather(*tasks)
```

---

## 15. Documentation

### Docstring Standards
```python
def calculate_discount(
    price: float,
    discount_percentage: float,
    tax_rate: float = 0.1
) -> float:
    """
    Calculate final price after discount and tax.

    Args:
        price: Original price of the item
        discount_percentage: Discount percentage (0-100)
        tax_rate: Tax rate as decimal (default: 0.1 for 10%)

    Returns:
        float: Final price after discount and tax

    Raises:
        ValueError: If discount_percentage is not between 0 and 100
        ValueError: If price is negative

    Example:
        >>> calculate_discount(100.0, 10.0)
        99.0
    """
    if not 0 <= discount_percentage <= 100:
        raise ValueError("Discount must be between 0 and 100")
    if price < 0:
        raise ValueError("Price cannot be negative")

    discounted_price = price * (1 - discount_percentage / 100)
    return discounted_price * (1 + tax_rate)
```

---

## Summary Checklist

- ✅ Follow PEP 8 style guidelines
- ✅ Use type hints for all functions and methods
- ✅ Implement layered architecture (API → Service → Repository)
- ✅ Use Pydantic for data validation
- ✅ Handle exceptions properly with custom exception classes
- ✅ Use dependency injection for loose coupling
- ✅ Write comprehensive docstrings
- ✅ Implement proper logging
- ✅ Use environment variables for configuration
- ✅ Write unit and integration tests
- ✅ Use async/await for I/O operations
- ✅ Follow RESTful API conventions
- ✅ Implement proper security measures
- ✅ Keep business logic separate from data access
- ✅ Use meaningful variable and function names
