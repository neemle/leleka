import { Controller, Get } from '@nestjs/common';
import { STAGES, Stage } from '../common/models';
import { StoreService } from '../common/store.service';

@Controller('pipeline')
export class PipelineController {
  constructor(private readonly store: StoreService) {}

  @Get()
  pipeline(): Record<Stage, { count: number; amount: number }> {
    const result = {} as Record<Stage, { count: number; amount: number }>;
    for (const stage of STAGES) result[stage] = { count: 0, amount: 0 };
    for (const deal of this.store.deals.values()) {
      result[deal.stage].count += 1;
      result[deal.stage].amount += deal.amount;
    }
    return result;
  }
}
