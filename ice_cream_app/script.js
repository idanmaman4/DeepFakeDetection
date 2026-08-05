const FLAVORS = [
  { id: "vanilla", name: "Madagascar Vanilla", desc: "Classic vanilla bean, rich and smooth.", emoji: "🍦", category: "classic", base: 3.5 },
  { id: "chocolate", name: "Double Chocolate", desc: "Cocoa ice cream loaded with chocolate chunks.", emoji: "🍫", category: "indulgent", base: 4.0 },
  { id: "strawberry", name: "Strawberry Fields", desc: "Fresh strawberry puree swirled throughout.", emoji: "🍓", category: "fruity", base: 3.75 },
  { id: "mint", name: "Mint Chocolate Chip", desc: "Cool mint with dark chocolate shavings.", emoji: "🌿", category: "classic", base: 3.75 },
  { id: "mango", name: "Golden Mango Sorbet", desc: "Dairy-free mango sorbet, bright and tangy.", emoji: "🥭", category: "vegan", base: 4.0 },
  { id: "cookies", name: "Cookies & Cream", desc: "Vanilla base packed with chocolate cookie bits.", emoji: "🍪", category: "indulgent", base: 4.25 },
  { id: "pistachio", name: "Roasted Pistachio", desc: "Nutty pistachio with a hint of sea salt.", emoji: "🥜", category: "classic", base: 4.5 },
  { id: "raspberry", name: "Raspberry Vegan Swirl", desc: "Coconut-milk base with raspberry ribbons.", emoji: "🫐", category: "vegan", base: 4.25 },
  { id: "caramel", name: "Salted Caramel", desc: "Buttery caramel ripple with sea salt flakes.", emoji: "🍮", category: "indulgent", base: 4.25 },
  { id: "lemon", name: "Lemon Basil Sorbet", desc: "Zesty lemon sorbet with a fresh basil note.", emoji: "🍋", category: "fruity", base: 3.75 },
];

const SIZES = [
  { id: "small", label: "Small", mult: 1 },
  { id: "medium", label: "Medium", mult: 1.35 },
  { id: "large", label: "Large", mult: 1.7 },
];

const TAX_RATE = 0.08;

let cart = [];
let activeFilter = "all";
const selectedSize = {};

const menuEl = document.getElementById("menu");
const filtersEl = document.getElementById("filters");
const cartPanel = document.getElementById("cart-panel");
const cartBackdrop = document.getElementById("cart-backdrop");
const cartItemsEl = document.getElementById("cart-items");
const cartCountEl = document.getElementById("cart-count");
const cartSubtotalEl = document.getElementById("cart-subtotal");
const cartTaxEl = document.getElementById("cart-tax");
const cartTotalEl = document.getElementById("cart-total");
const checkoutBtn = document.getElementById("checkout-btn");
const toastEl = document.getElementById("toast");

function formatPrice(n) {
  return `$${n.toFixed(2)}`;
}

function renderMenu() {
  menuEl.innerHTML = "";
  const flavors = FLAVORS.filter(f => activeFilter === "all" || f.category === activeFilter);

  flavors.forEach(flavor => {
    if (!selectedSize[flavor.id]) selectedSize[flavor.id] = "small";

    const card = document.createElement("div");
    card.className = "flavor-card";
    card.innerHTML = `
      <div class="flavor-swatch">${flavor.emoji}</div>
      <div class="flavor-body">
        <span class="flavor-tag">${flavor.category}</span>
        <p class="flavor-name">${flavor.name}</p>
        <p class="flavor-desc">${flavor.desc}</p>
        <div class="size-row" data-flavor="${flavor.id}">
          ${SIZES.map(s => `
            <button class="size-btn ${selectedSize[flavor.id] === s.id ? "selected" : ""}" data-size="${s.id}">
              ${s.label}<br>${formatPrice(flavor.base * s.mult)}
            </button>
          `).join("")}
        </div>
        <button class="add-btn" data-flavor="${flavor.id}">Add to Cart</button>
      </div>
    `;
    menuEl.appendChild(card);
  });
}

function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => toastEl.classList.remove("show"), 1600);
}

function addToCart(flavorId) {
  const flavor = FLAVORS.find(f => f.id === flavorId);
  const sizeId = selectedSize[flavorId];
  const size = SIZES.find(s => s.id === sizeId);
  const price = flavor.base * size.mult;

  const existing = cart.find(item => item.flavorId === flavorId && item.sizeId === sizeId);
  if (existing) {
    existing.qty += 1;
  } else {
    cart.push({ flavorId, sizeId, name: flavor.name, emoji: flavor.emoji, sizeLabel: size.label, price, qty: 1 });
  }
  showToast(`Added ${flavor.name} (${size.label}) 🍦`);
  renderCart();
}

function removeFromCart(index) {
  cart.splice(index, 1);
  renderCart();
}

function renderCart() {
  const totalQty = cart.reduce((sum, i) => sum + i.qty, 0);
  cartCountEl.textContent = totalQty;

  if (cart.length === 0) {
    cartItemsEl.innerHTML = `<div class="cart-empty">Your cart is empty.<br>Add some scoops! 🍨</div>`;
    checkoutBtn.disabled = true;
  } else {
    cartItemsEl.innerHTML = cart.map((item, idx) => `
      <div class="cart-item">
        <div class="cart-item-info">
          <div class="cart-item-name">${item.emoji} ${item.name}</div>
          <div class="cart-item-meta">${item.sizeLabel} × ${item.qty} — ${formatPrice(item.price * item.qty)}</div>
        </div>
        <button class="cart-item-remove" data-idx="${idx}">Remove</button>
      </div>
    `).join("");
    checkoutBtn.disabled = false;
  }

  const subtotal = cart.reduce((sum, i) => sum + i.price * i.qty, 0);
  const tax = subtotal * TAX_RATE;
  const total = subtotal + tax;

  cartSubtotalEl.textContent = formatPrice(subtotal);
  cartTaxEl.textContent = formatPrice(tax);
  cartTotalEl.textContent = formatPrice(total);
}

function openCart() {
  cartPanel.classList.add("open");
  cartBackdrop.classList.add("open");
  cartPanel.setAttribute("aria-hidden", "false");
}

function closeCart() {
  cartPanel.classList.remove("open");
  cartBackdrop.classList.remove("open");
  cartPanel.setAttribute("aria-hidden", "true");
}

// Event delegation
menuEl.addEventListener("click", e => {
  const sizeBtn = e.target.closest(".size-btn");
  if (sizeBtn) {
    const row = sizeBtn.closest(".size-row");
    const flavorId = row.dataset.flavor;
    selectedSize[flavorId] = sizeBtn.dataset.size;
    renderMenu();
    return;
  }
  const addBtn = e.target.closest(".add-btn");
  if (addBtn) {
    addToCart(addBtn.dataset.flavor);
  }
});

filtersEl.addEventListener("click", e => {
  const btn = e.target.closest(".filter-btn");
  if (!btn) return;
  activeFilter = btn.dataset.filter;
  document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderMenu();
});

cartItemsEl.addEventListener("click", e => {
  const btn = e.target.closest(".cart-item-remove");
  if (!btn) return;
  removeFromCart(Number(btn.dataset.idx));
});

document.getElementById("cart-toggle").addEventListener("click", openCart);
document.getElementById("cart-close").addEventListener("click", closeCart);
cartBackdrop.addEventListener("click", closeCart);

checkoutBtn.addEventListener("click", () => {
  showToast("Order placed! Thanks for your sweet tooth 🍨");
  cart = [];
  renderCart();
  closeCart();
});

renderMenu();
renderCart();
