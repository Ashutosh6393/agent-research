"""Link an approved sign-in identity to an existing user."""

import sqlalchemy as sa
from alembic import op

revision = "0008_oidc_identities"
down_revision = "0007_evaluation_results"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "oidc_identities",
        sa.Column("issuer", sa.String(512), primary_key=True),
        sa.Column("subject", sa.String(255), primary_key=True),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("oidc_identities")
