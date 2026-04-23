from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class BrandMatch:
    brand: str
    match_indexes: tuple[int, int]

    def __len__(self) -> int:
        return self.match_indexes[1] - self.match_indexes[0]


@dataclass(slots=True)
class TextLine:
    text: str
    header: bool = False
    part_of_list: bool = False
    brand_matches: list[BrandMatch] = field(default_factory=list)

    def add_brand_match(self, brand_match: BrandMatch) -> None:
        self.brand_matches.append(brand_match)


@dataclass(slots=True)
class Chunks:
    lines: list[TextLine]
    seen_brands: set[str] = field(default_factory=set)
    main_brand: str | None = None

    def add_seen_brand(self, brand: str) -> None:
        self.seen_brands.add(brand)

    def add_main_brand(self, brand: str) -> None:
        self.main_brand = brand
