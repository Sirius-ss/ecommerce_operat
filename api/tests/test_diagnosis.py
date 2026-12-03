from app.db.session import SessionLocal
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from app.models import Product
from app.services.diagnosis import generate_product_diagnosis


def test_generate_product_diagnosis():
    with SessionLocal() as session:
        statement = (
            select(Product)
            .where(Product.id == 1)
            .options(selectinload(Product.competitors))
        )
        product: Product = session.scalars(statement).first()

        result = generate_product_diagnosis(product)

        assert result is not None
