use thiserror::Error;

#[derive(Debug, Error)]
pub enum BfError {
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Insufficient observations: {0}")]
    InsufficientData(String),

    #[error("Numerical failure: {0}")]
    Numerical(String),

    #[error("Design matrix error: {0}")]
    Design(String),

    #[error("Operation cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, BfError>;
