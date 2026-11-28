const button = document.getElementById('download-full');
const label = button.textContent;

button.addEventListener('click', async () => {
  button.disabled = true;
  button.textContent = 'Рендерим полный кадр…';
  try {
    const settings = Object.fromEntries([...document.querySelectorAll('#controls .setting')].map(
      el => [el.querySelector('input[type=range]').id.slice(7), el.querySelector('input[type=number]').valueAsNumber],
    ));
    const response = await fetch(location.pathname + '/tiff', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({settings, noise: document.getElementById('noise').checked}),
    });
    if (!response.ok) {
      const result = await response.json();
      throw new Error(result.error || 'Не удалось сохранить TIFF.');
    }
    const url = URL.createObjectURL(await response.blob());
    const a = document.createElement('a');
    a.href = url;
    a.download = 'fish001-z002-core-light.tiff';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    button.textContent = label;
  } catch (error) {
    button.textContent = error.message;
    setTimeout(() => { button.textContent = label; }, 3500);
  } finally {
    button.disabled = false;
  }
});
