# 7.5. cudaAsyncNotificationInfo_t

**Source:** structcudaAsyncNotificationInfo__t.html


### Public Variables

unsigned long long bytesOverBudget

cudaAsyncNotificationInfo_t::@38 info

cudaAsyncNotificationInfo_t::@38::@39 overBudget

cudaAsyncNotificationType type


### Variables

unsigned long long cudaAsyncNotificationInfo_t::bytesOverBudget


The number of bytes that the process has allocated above its device memory budget

cudaAsyncNotificationInfo_t::@38 cudaAsyncNotificationInfo_t::info


Information about the notification. `type` must be checked in order to interpret this field.

cudaAsyncNotificationInfo_t::@38::@39 cudaAsyncNotificationInfo_t::overBudget


Information about notifications of type `cudaAsyncNotificationTypeOverBudget`

cudaAsyncNotificationTypecudaAsyncNotificationInfo_t::type


The type of notification being sent

* * *
