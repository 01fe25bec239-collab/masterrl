import { QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { expect, it, vi } from 'vitest';
import { axeViolations } from '../../../app/session/test-render';
import { createQueryClient } from '../../../lib/api';
import { server } from '../../../mocks/test-setup';
import { widgetFor } from '../components.registry';

it('pins the sorted registry files and clears the pin when changing versions', async () => {
  const mv = 'mv_' + '1'.repeat(26);
  const files = [
    { path: 'preference.json', sha256: 'a'.repeat(64) },
    { path: 'model.safetensors', sha256: 'b'.repeat(64) },
  ];
  server.use(
    http.get('*/model-versions/' + mv, () =>
      HttpResponse.json({ id: mv, state: 'READY', files, weights_sha256: 'b'.repeat(64) }),
    ),
  );
  const onChange = vi.fn();
  const item = {
    id: 'rm',
    weight: 1,
    use: 'builtin/learned_rm@1',
    params: { model_version_id: mv },
  };
  const Editor = widgetFor(item.use).editor;
  const { container } = render(
    <QueryClientProvider client={createQueryClient()}>
      <main>
        <h1>Reward</h1>
        <Editor item={item} project="prj_lab" onChange={onChange} />
      </main>
    </QueryClientProvider>,
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Use this version' }));
  expect(onChange).toHaveBeenCalledWith({
    ...item,
    params: {
      ...item.params,
      manifest_sha256: 'fd01c3b82bf79ff7f7495cacca6537fa9702ba319638794d3de6a4c9dd596877',
    },
  });
  fireEvent.change(screen.getByRole('textbox', { name: 'Reward model version ID' }), {
    target: { value: 'mv_' },
  });
  expect(onChange).toHaveBeenLastCalledWith({
    ...item,
    params: { model_version_id: 'mv_', manifest_sha256: '' },
  });
  expect(await axeViolations(container)).toEqual([]);
});
