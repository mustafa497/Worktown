"""Scraper knowledge quality: store-feed product docs and clean page text (offline)."""
from worktown.harness.guardrails import ungrounded_numbers
from worktown.ingest.loaders import html_to_markdown
from worktown.ingest.scraper import LOW_VALUE, _money, jsonld_prices, product_markdown

PRODUCT = {
    "title": "Test Granola", "handle": "test-granola", "product_type": "Granola",
    "tags": ["gluten free", "no added sugar"],
    "body_html": "<p>Made with <strong>oats</strong> and honey.</p><ul><li>High fibre</li></ul>",
    "options": [{"name": "Size"}],
    "variants": [
        {"title": "200gm", "price": "1150.00", "compare_at_price": "1350.00", "available": True},
        {"title": "400gm", "price": "2475.00", "compare_at_price": None, "available": False},
    ],
}


def test_money_matches_how_shops_print_prices():
    assert _money("1150.00", "PKR") == "PKR 1,150"
    assert _money("19.99", "USD") == "USD 19.99"
    assert _money(None, "PKR") == ""


def test_product_doc_has_description_and_every_size_price():
    url, title, md = product_markdown(PRODUCT, "https://shop.example", "PKR")
    assert url == "https://shop.example/products/test-granola" and title == "Test Granola"
    assert "Made with oats and honey." in md and "High fibre" in md
    assert "- Size: 200gm: PKR 1,150 (on sale, regular PKR 1,350)" in md
    assert "- Size: 400gm: PKR 2,475 (sold out)" in md
    assert "Tags: gluten free, no added sugar" in md


def test_feed_prices_pass_the_grounding_check():
    _, _, md = product_markdown(PRODUCT, "https://shop.example", "PKR")
    assert ungrounded_numbers("The 400gm size is Rs 2,475 and 200gm is 1150.", md) == []


def test_single_variant_product_uses_its_title():
    p = {**PRODUCT, "options": [{"name": "Title"}],
         "variants": [{"title": "Default Title", "price": "580.00", "compare_at_price": "725.00"}]}
    _, _, md = product_markdown(p, "https://shop.example", "PKR")
    assert "- Test Granola: PKR 580 (on sale, regular PKR 725)" in md


def test_product_card_text_is_written_once_and_widget_noise_removed():
    html = """<main><ul><li><a>Almond Granola</a> Sale <h3>Almond Granola</h3>
      <span>4.8 / 5.0 (5) 5 total reviews</span>
      Regular price From Rs.550 PKR Regular price Rs.750 PKR Sale price From Rs.550 PKR
      Unit price / per Choose options</li></ul></main>"""
    _, md = html_to_markdown(html)
    assert md.count("Almond Granola") == 1
    assert "Price From Rs.550 PKR (regular Rs.750 PKR)" in md
    assert "rated 4.8/5 (5 reviews)" in md
    assert "Unit price" not in md and "Choose options" not in md


def test_regular_price_lower_than_price_is_not_called_a_sale():
    p = {**PRODUCT, "variants": [{"title": "300gm", "price": "1750.00", "compare_at_price": "750.00"}]}
    _, _, md = product_markdown(p, "https://shop.example", "PKR")
    assert "- Size: 300gm: PKR 1,750" in md and "on sale" not in md


def test_bundle_with_many_combinations_is_summarised():
    flavours = ["A", "B", "C", "D"]
    variants = [{"title": f"{a} / {b} / {c}", "price": "4465.00", "compare_at_price": "5250.00"}
                for a in flavours for b in flavours for c in flavours]  # 64 combinations
    opts = [{"name": f"Granola {i}", "values": flavours} for i in (1, 2, 3)]
    _, _, md = product_markdown({**PRODUCT, "variants": variants, "options": opts}, "https://shop.example", "PKR")
    assert "- 64 option combinations: PKR 4,465 (on sale, regular PKR 5,250)" in md
    assert "- Granola 1 choices: A, B, C, D" in md
    assert md.count("PKR 4,465") == 1


def test_jsonld_product_group_gives_every_size_price():
    html = """<html><head><script type="application/ld+json">{"@type": "ProductGroup",
      "name": "Protein Oats", "hasVariant": [
        {"@type": "Product", "name": "Protein Oats - 100gm",
         "offers": {"@type": "Offer", "price": "1150.00", "priceCurrency": "PKR",
                    "availability": "http://schema.org/InStock"}},
        {"@type": "Product", "name": "Protein Oats - 250gm",
         "offers": {"@type": "Offer", "price": "2475.00", "priceCurrency": "PKR",
                    "availability": "http://schema.org/OutOfStock"}}]}</script></head><body></body></html>"""
    md = jsonld_prices(html)
    assert "## Protein Oats prices and sizes" in md
    assert "- Protein Oats - 100gm: PKR 1,150" in md
    assert "- Protein Oats - 250gm: PKR 2,475 (sold out)" in md


def test_review_widgets_are_dropped_but_preview_sections_kept():
    html = """<main><p>Our granola is baked fresh in Karachi.</p>
      <div class="jdgm-review-widget"><p>Love it! Best granola ever, five stars.</p></div>
      <section id="testimonials"><p>Hear from our fans: amazing taste.</p></section>
      <div class="product-preview"><p>Preview: new flavour coming in March.</p></div></main>"""
    _, md = html_to_markdown(html)
    assert "baked fresh in Karachi" in md and "new flavour coming in March" in md
    assert "Best granola ever" not in md and "amazing taste" not in md


def test_testimonial_section_found_by_heading_is_dropped():
    html = """<main><section><h2>Our Story</h2><p>Started in 2019 in Lahore.</p></section>
      <section><h2>Hear From Our Fans</h2><p>So tasty, my kids love it.</p></section>
      <section><h2>Shipping</h2><p>We read every customer review and reply within a day.</p></section></main>"""
    _, md = html_to_markdown(html)
    assert "Started in 2019" in md and "reply within a day" in md
    assert "my kids love it" not in md


def test_table_rows_keep_values_next_to_their_labels():
    html = """<main><table><tr><th>Product Type</th><th>Delivery</th></tr>
      <tr><td>In Stock</td><td>5 - 7 Working Days</td></tr>
      <tr><td>Pre-Order</td><td>Upon release</td></tr></table></main>"""
    _, md = html_to_markdown(html)
    # Each row names its columns, so a row is readable on its own (RAGFlow-style tables).
    assert "Product Type: In Stock; Delivery: 5 - 7 Working Days" in md
    assert "Product Type: Pre-Order; Delivery: Upon release" in md
    assert md.count("5 - 7 Working Days") == 1


def test_low_value_pages_are_skipped():
    for u in ["https://s.example/cart", "https://s.example/account/login",
              "https://s.example/collections/all?sort_by=price", "https://s.example/search?q=x"]:
        assert LOW_VALUE.search(u), u
    for u in ["https://s.example/pages/about", "https://s.example/collections/granola"]:
        assert not LOW_VALUE.search(u), u
